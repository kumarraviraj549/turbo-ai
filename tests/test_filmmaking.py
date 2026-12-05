import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tubeforge import filmmaking, jobs, planner, quality


def _plan():
    return planner.CinematicPlan(
        title="The Last Crossing",
        characters=[planner.Character(name="Ada", look="Red coat, short dark hair")],
        environments=[planner.Environment(name="Harbor", look="Stone harbor at dawn")],
        objects=[planner.StoryObject(name="Key", description="Brass key with a blue ribbon")],
        scenes=[
            planner.Scene(
                id="scene-1", title="The Harbor", characters=["Ada"], environment="Harbor",
                objects=["Key"], duration=5,
            ),
            planner.Scene(
                id="scene-2", title="The Crossing", characters=["Ada"], environment="Harbor",
                objects=["Key"], duration=5,
            ),
        ],
    )


def _project(root, plan=None):
    plan = plan or _plan()
    project = jobs.Project({
        "id": "test-film",
        "settings": {"char_refs": {}, "rolling_backups": False},
        "plan": plan.model_dump(by_alias=True),
        "scene_state": {},
        "rev": 0,
        "film_director": {},
        "visualBible": {"approved": False},
    })
    project.set_plan(plan)
    return project


class FilmmakingTests(unittest.TestCase):
    def test_legacy_named_entities_receive_repeatable_ids(self):
        self.assertEqual(
            planner.Character.model_validate({"name": "Ada"}).id,
            planner.Character.model_validate({"name": "Ada"}).id,
        )
        self.assertEqual(
            planner.Environment.model_validate({"name": "Harbor"}).id,
            planner.Environment.model_validate({"name": "Harbor"}).id,
        )
        self.assertEqual(
            planner.StoryObject.model_validate({"name": "Key"}).id,
            planner.StoryObject.model_validate({"name": "Key"}).id,
        )

    def test_director_proposals_reject_fields_outside_action_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(jobs, "STUDIO_ROOT", Path(directory)):
                project = _project(directory)
                payload = {"actions": [{
                    "id": "unsafe", "type": "modify_shot", "scene_id": "scene-1",
                    "title": "Replace media", "updates": {"hero_clip": "unreviewed.mp4"},
                }]}
                with self.assertRaisesRegex(ValueError, "unsupported updates"):
                    filmmaking._validate_actions(payload, project, "scene-1")

    def test_only_selected_director_actions_apply_and_persist_status(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project = _project(directory)
            project.data["film_director"]["latest_proposal"] = {
                "id": "proposal",
                "status": "pending",
                "actions": [
                    {"id": "chosen", "type": "generate_video", "scene_id": "scene-1",
                     "title": "Prepare a motion prompt", "updates": {"video_prompt": "Track beside Ada."}},
                    {"id": "not-chosen", "type": "change_lighting", "scene_id": "scene-1",
                     "title": "Change the light", "updates": {"lighting": "Candlelight"}},
                ],
            }
            result = filmmaking.apply_actions(project, "proposal", ["chosen"])
            self.assertEqual(result["action_ids"], ["chosen"])
            self.assertEqual(project.plan.scenes[0].video_prompt, "Track beside Ada.")
            self.assertNotEqual(project.plan.scenes[0].lighting, "Candlelight")
            proposal = project.data["film_director"]["latest_proposal"]
            self.assertEqual(proposal["actions"][0]["status"], "approved")
            self.assertNotIn("status", proposal["actions"][1])
            self.assertEqual(proposal["status"], "partially_approved")

    def test_failed_selected_batch_does_not_leave_partial_director_changes(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project = _project(directory)
            project.data["film_director"]["latest_proposal"] = {
                "id": "proposal",
                "actions": [
                    {"id": "first", "type": "create_alternatives", "scene_id": "scene-1",
                     "title": "Offer options", "updates": {"alternatives": [
                         {"video_prompt": "Option one"}, {"video_prompt": "Option two"},
                     ]}},
                    {"id": "invalid", "type": "modify_shot", "scene_id": "scene-1",
                     "title": "Use an unknown character",
                     "updates": {"characters": ["Unknown"], "video_prompt": "A new shot."}},
                ],
            }
            with self.assertRaisesRegex(ValueError, "unknown characters"):
                filmmaking.apply_actions(project, "proposal", ["first", "invalid"])
            self.assertNotIn("alternatives", project.data["film_director"])
            self.assertEqual(project.plan.scenes[0].video_prompt, "")
            self.assertNotIn("status", project.data["film_director"]["latest_proposal"]["actions"][0])

    def test_selected_clip_replacement_keeps_the_previous_asset_in_history(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            previous = Path(directory) / "previous.mp4"
            candidate = Path(directory) / "candidate.mp4"
            previous.write_bytes(b"old clip")
            candidate.write_bytes(b"new clip")
            plan = _plan()
            plan.scenes[0].hero_clip = str(previous)
            project = _project(directory, plan)
            project.state("scene-1")["video_versions"] = [{
                "id": "candidate-v2", "path": str(candidate), "status": "candidate",
                "approved": False,
            }]
            project.data["film_director"]["latest_proposal"] = {
                "id": "proposal",
                "actions": [{
                    "id": "replace", "type": "replace_clip", "scene_id": "scene-1",
                    "title": "Use the new candidate",
                    "updates": {"version_id": "candidate-v2"},
                }],
            }
            filmmaking.apply_actions(project, "proposal", ["replace"])
            self.assertEqual(project.plan.scenes[0].hero_clip, str(candidate))
            self.assertIn(str(previous), project.state("scene-1")["video_active_history"])
            self.assertTrue(project.state("scene-1")["video_versions"][0]["approved"])

    def test_reference_additions_do_not_unapprove_visual_bible(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project = _project(directory)
            reference = Path(directory) / "reference.png"
            reference.write_bytes(b"test")
            jobs.ensure_visual_bible(project)["approved"] = True
            project.settings["char_refs"]["Ada"] = str(reference)
            plan = project.plan
            plan.environments[0].reference_images.append(str(reference))
            plan.objects[0].reference_images.append(str(reference))
            project.set_plan(plan)
            self.assertTrue(project.data["visualBible"]["approved"])

    def test_legacy_bible_references_migrate_to_stable_entities_and_scene_inputs(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            reference = Path(directory) / "legacy-reference.png"
            reference.write_bytes(b"reference")
            plan = _plan()
            project = jobs.Project({
                "id": "test-film",
                "settings": {"char_refs": {}, "rolling_backups": False},
                "plan": plan.model_dump(by_alias=True),
                "scene_state": {},
                "rev": 0,
                "visualBible": {
                    "approved": False,
                    "environments": [{
                        "id": "old-location-id", "name": "Harbor",
                        "referenceImages": [str(reference)],
                    }],
                    "objects": [{
                        "id": "old-object-id", "name": "Key",
                        "referenceImages": [str(reference)],
                    }],
                },
            })
            jobs.ensure_visual_bible(project)
            migrated_plan = project.plan
            self.assertIn(str(reference), migrated_plan.environments[0].reference_images)
            self.assertIn(str(reference), migrated_plan.objects[0].reference_images)
            scene_refs = filmmaking.scene_reference_paths(project, migrated_plan.scenes[0])
            self.assertIn(reference, scene_refs["environment"])
            self.assertIn(reference, scene_refs["object"])

    def test_continuity_report_finds_missing_recurring_entity_references(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project = _project(directory)
            report = filmmaking.analyze_continuity(project)
            kinds = {item["kind"] for item in report["findings"]}
            self.assertIn("missing_character_reference", kinds)
            self.assertIn("missing_environment_reference", kinds)
            self.assertIn("missing_object_reference", kinds)
            self.assertIn("no face recognition", report["scope"])

    def test_previous_scene_final_frame_is_extracted_once_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            plan = _plan()
            source = Path(directory) / "approved.mp4"
            source.write_bytes(b"clip")
            plan.scenes[0].hero_clip = str(Path(directory) / "missing-approved.mp4")
            project = _project(directory, plan)
            project.state("scene-1")["clip"] = str(source)

            def write_frame(_source, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"frame")
                return target

            with patch.object(jobs, "extract_hero_last_frame", side_effect=write_frame) as extract:
                first = filmmaking.use_previous_scene_final_frame(project, "scene-2")
                second = filmmaking.use_previous_scene_final_frame(project, "scene-2")
            self.assertEqual(first, second)
            extract.assert_called_once()
            state = project.state("scene-2")
            self.assertEqual(state["continuity_first_frame"], str(first))
            self.assertEqual(state["continuity_source_scene_id"], "scene-1")

    def test_clip_qa_samples_frames_and_labels_heuristic_warnings(self):
        class FakeCapture:
            def __init__(self):
                self.position = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == quality.cv2.CAP_PROP_FRAME_COUNT:
                    return 100
                if prop == quality.cv2.CAP_PROP_FRAME_WIDTH:
                    return 160
                if prop == quality.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 90
                return 0

            def set(self, _prop, value):
                self.position = value

            def read(self):
                return True, np.zeros((90, 160, 3), dtype=np.uint8)

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "static.mp4"
            video_path.write_bytes(b"mock video")
            with patch.object(quality.cv2, "VideoCapture", return_value=FakeCapture()):
                report = quality.inspect_clip(video_path, max_samples=4)
        self.assertEqual(report["checks"]["sampled_frames"], 4)
        self.assertEqual(report["status"], "review")
        self.assertTrue(any("nearly identical" in issue for issue in report["issues"]))
        self.assertIn("Heuristic only", report["note"])


if __name__ == "__main__":
    unittest.main()
