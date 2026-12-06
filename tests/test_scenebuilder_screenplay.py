import json
import threading
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from PIL import Image

from tubeforge import advanced_features, comfyui_bridge, filmmaking, jobs, planner, video


class SceneBuilderScreenplayTests(unittest.TestCase):
    def test_environment_list_descriptions_accept_scalar_model_output(self):
        plan = planner.CinematicPlan.model_validate({
            "environments": [{
                "name": "Inside the heart",
                "background_elements": "Silhouetted cellular tracts flexing rhythmically",
                "props": "Floating platelets and nutrient debris",
            }],
        })
        environment = plan.environments[0]
        self.assertEqual(environment.background_elements, ["Silhouetted cellular tracts flexing rhythmically"])
        self.assertEqual(environment.props, ["Floating platelets and nutrient debris"])
        self.assertIn("Floating platelets", environment.visual_description())

    def test_fountain_beats_split_into_dialogue_coverage_with_pause_and_props(self):
        screenplay = """INT. HARBOR OFFICE - NIGHT
Rain ticks against the window. A silver key rests beside a wet coat.
STATE: jacket wet from rain

ADA
We should leave now.

BOB
Not without the key.
SUBTEXT: Bob is afraid to reveal what he knows.
PAUSE: 3s
"""
        beats = planner.parse_fountain_screenplay(screenplay)
        self.assertEqual(len(beats), 1)
        self.assertEqual([line.speaker for line in beats[0].dialogue], ["ADA", "BOB"])
        self.assertEqual(beats[0].pause_duration_sec, 3.0)
        self.assertIn("jacket wet from rain", beats[0].world_state_tags)

        plan = planner.plan_from_fountain(screenplay, "The Key", scene_duration=10)
        self.assertEqual(len(plan.scenes), 5)
        self.assertTrue(any("Over-the-Shoulder" in scene.title for scene in plan.scenes))
        self.assertTrue(any("Silent Reaction" in scene.title for scene in plan.scenes))
        self.assertTrue(any("Prop Insert" in scene.title for scene in plan.scenes))
        self.assertTrue(all(not scene.narration for scene in plan.scenes))
        self.assertGreaterEqual(
            next(scene.duration for scene in plan.scenes if "Silent Reaction" in scene.title), 3.0,
        )

    def test_legacy_scenes_keep_safe_screenplay_and_continuity_defaults(self):
        scene = planner.Scene.model_validate({"id": "legacy", "title": "Old project scene"})
        self.assertEqual(scene.continuity_mode, "jump_to")
        self.assertEqual(scene.eyeline_direction, "center")
        self.assertEqual(scene.world_state_tags, [])
        self.assertEqual(scene.dramatic_pause_sec, 0.0)
        self.assertEqual(jobs.DEFAULT_SETTINGS["production_mode"], "youtube_narrated")
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project_id = "legacy-" + uuid.uuid4().hex[:8]
            project_dir = Path(directory) / project_id
            project_dir.mkdir()
            (project_dir / "project.json").write_text(json.dumps({
                "id": project_id, "idea": "Old project",
                "settings": {"rolling_backups": False},
                "plan": {"scenes": [{"id": "legacy", "title": "Old scene"}]},
                "scene_state": {},
            }), encoding="utf-8")
            loaded = jobs.load_project(project_id)
            self.assertEqual(loaded.settings["production_mode"], "youtube_narrated")
            self.assertEqual(loaded.plan.scenes[0].continuity_mode, "jump_to")

    def test_project_without_idea_uses_plan_title_as_safe_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project_dir = root / "missing-idea"
            project_dir.mkdir()
            (project_dir / "project.json").write_text(json.dumps({
                "id": "missing-idea", "settings": {},
                "plan": {"title": "Recovered screenplay", "scenes": []},
                "scene_state": {},
            }), encoding="utf-8")
            with patch.object(jobs, "STUDIO_ROOT", root):
                project = jobs.load_project("missing-idea")
                self.assertEqual(project.data["idea"], "Recovered screenplay")
            with jobs._OPEN_LOCK:
                jobs._OPEN.pop("missing-idea", None)

    def test_world_state_propagates_until_explicitly_cleared(self):
        plan = planner.CinematicPlan(scenes=[
            planner.Scene(id="one", world_state_tags=["jacket wet from rain", "holding silver key"]),
            planner.Scene(id="two", world_state_tags=["broken glasses"]),
            planner.Scene(id="three", world_state_clears=["holding silver key"]),
        ])
        self.assertEqual(
            filmmaking.world_state_for_scene(plan, 1),
            ["jacket wet from rain", "holding silver key", "broken glasses"],
        )
        self.assertEqual(
            filmmaking.world_state_for_scene(plan, 2),
            ["jacket wet from rain", "broken glasses"],
        )

    def test_continuity_review_warns_about_repeated_dialogue_eyeline(self):
        plan = planner.CinematicPlan(
            characters=[planner.Character(name="Ada"), planner.Character(name="Bo")],
            environments=[planner.Environment(name="Kitchen")],
            scenes=[
                planner.Scene(id="a", environment="Kitchen", eyeline_direction="left",
                              dialogue=[{"speaker": "Ada", "line": "Go."}]),
                planner.Scene(id="b", environment="Kitchen", eyeline_direction="left",
                              dialogue=[{"speaker": "Bo", "line": "No."}]),
            ],
        )
        project = jobs.Project({
            "id": "eyeline-test", "settings": dict(jobs.DEFAULT_SETTINGS),
            "plan": plan.model_dump(by_alias=True), "scene_state": {},
            "visualBible": {"approved": False},
        })
        project.set_plan(plan)
        report = filmmaking.analyze_continuity(project)
        self.assertTrue(any(item["kind"] == "eyeline_axis" for item in report["findings"]))

    def test_show_dont_tell_edits_require_approval_and_reject_stale_narration(self):
        scene = planner.Scene(id="narrated", narration="She opens the silver door.", image_prompt="She opens a silver door.")
        plan = planner.CinematicPlan(scenes=[scene])
        project = jobs.Project({
            "id": "audit-approval", "settings": dict(jobs.DEFAULT_SETTINGS),
            "plan": plan.model_dump(by_alias=True), "scene_state": {},
            "film_director": {"show_dont_tell": {"status": "pending", "findings": [{
                "id": "finding", "scene_id": scene.id, "original_narration": scene.narration,
                "replacement_narration": "What waits beyond it will change everything.",
                "status": "pending",
            }]}},
        })
        project.set_plan(plan)
        self.assertEqual(project.plan.scenes[0].narration, "She opens the silver door.")
        self.assertEqual(filmmaking.approve_show_dont_tell(project, ["finding"]), 1)
        self.assertEqual(project.plan.scenes[0].narration, "What waits beyond it will change everything.")

    def test_trim_before_extend_extracts_tail_candidates_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "hero.mp4"
            source.write_bytes(b"original")

            def fake_run(command, **_kwargs):
                if command[0] == "ffprobe":
                    return SimpleNamespace(
                        returncode=0, stdout=json.dumps({
                            "streams": [{"r_frame_rate": "25/1"}],
                            "format": {"duration": "10.0"},
                        }), stderr="",
                    )
                target = Path(command[-1])
                Image.new("RGB", (16, 16), (90, 90, 90)).save(target, "PNG")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(jobs.subprocess, "run", side_effect=fake_run):
                candidates = jobs.extract_frame_candidates(source, root / "candidates")
            self.assertEqual(len(candidates), 10)
            self.assertAlmostEqual(candidates[0]["timestamp"], 8.0)
            self.assertEqual(candidates[0]["fps"], 25.0)
            self.assertTrue(Path(candidates[0]["path"]).is_file())

            trimmed_target = root / "trimmed.mp4"

            def fake_trim(command, **_kwargs):
                Path(command[-1]).write_bytes(b"trimmed")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(jobs.subprocess, "run", side_effect=fake_trim):
                jobs.trim_video_before_extend(source, trimmed_target, 8.0, 25.0)
            self.assertEqual(source.read_bytes(), b"original")
            self.assertEqual(trimmed_target.read_bytes(), b"trimmed")

    def test_shot_tier_router_balances_targets_and_never_selects_paid_video(self):
        scenes = [
            planner.Scene(
                id=f"scene-{index}", title=(
                    "Hero dialogue close-up" if index % 4 == 0
                    else "Wide atmospheric city establishing shot" if index % 4 == 1
                    else "Silent prop insert detail" if index % 4 == 2
                    else "Character action across the room"
                ),
                action="The subject moves through the scene.",
                dialogue=[{"speaker": "Ada", "line": "Look."}] if index % 4 == 0 else [],
            )
            for index in range(40)
        ]
        plan = planner.CinematicPlan(scenes=scenes)
        counts = filmmaking.assign_shot_tiers(plan, {})
        self.assertEqual(counts, {1: 12, 2: 18, 3: 10})
        tier_one = [scene for scene in plan.scenes if scene.shot_tier == 1]
        self.assertTrue(all(scene.source == "flow_manual" and scene.is_hero_scene for scene in tier_one))
        self.assertTrue(all(scene.video_source == "depthflow_3d"
                            for scene in plan.scenes if scene.shot_tier == 2))
        self.assertTrue(all(scene.video_source == "original_motion"
                            for scene in plan.scenes if scene.shot_tier == 3))

    def test_flow_pack_exports_both_keyframes_and_world_continuity(self):
        scene = planner.Scene(
            id="hero", title="The handoff", video_prompt="Track as Ada turns.",
            continuity_mode="extend", eyeline_direction="left",
        )
        plan = planner.CinematicPlan(title="The Crossing", scenes=[scene])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start, end = root / "start.png", root / "end.png"
            start.write_bytes(b"start")
            end.write_bytes(b"end")
            pack_path = video.export_flow_pack(
                scene, start, root / "flow.json", plan=plan, scene_index=1,
                last_frame=end, world_state_tags=["jacket wet from rain"],
            )
            pack = json.loads(pack_path.read_text(encoding="utf-8"))
        self.assertEqual(pack["keyframe_mode"], "first_last")
        self.assertEqual(pack["start_keyframe"], str(start))
        self.assertEqual(pack["end_keyframe"], str(end))
        self.assertEqual(pack["world_state_tags"], ["jacket wet from rain"])
        self.assertEqual(pack["continuity_mode"], "extend")
        self.assertIn("seamlessly", pack["camera_action_prompt"])
        self.assertFalse(pack["automation"])

    def test_flow_end_keyframe_uses_free_only_image_route(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            scene = planner.Scene(id="hero", title="Arrival", is_hero_scene=True, ending_frame="Ada reaches the door.")
            plan = planner.CinematicPlan(scenes=[scene])
            project = jobs.Project({
                "id": "flow-free-test", "settings": dict(jobs.DEFAULT_SETTINGS),
                "plan": plan.model_dump(by_alias=True), "scene_state": {},
            })
            project.set_plan(plan)
            start = project.scene_dir(scene.id) / "start.png"
            start.parent.mkdir(parents=True, exist_ok=True)
            start.write_bytes(b"start")
            kwargs_seen = {}

            def fake_generate(_prompt, output, *_args, **kwargs):
                kwargs_seen.update(kwargs)
                Path(output).write_bytes(b"end")
                return SimpleNamespace(engine="cf_flux1_schnell", model="free", warnings=[])

            with patch.object(jobs.images, "generate_image", side_effect=fake_generate):
                end = jobs.generate_flow_end_keyframe(project, scene, start)
            self.assertTrue(end.is_file())
            self.assertEqual(end.read_bytes(), b"end")
        self.assertFalse(kwargs_seen["allow_paid"])
        self.assertFalse(kwargs_seen["allow_stock"])
        self.assertIn(start, kwargs_seen["refs"])

    def test_region_mask_is_binary_and_saved_as_png(self):
        with tempfile.TemporaryDirectory() as directory:
            target = advanced_features.create_binary_region_mask(
                100, 80, 10, 10, 20, 25, Path(directory) / "scene" / "mask.png",
            )
            with Image.open(target) as mask:
                self.assertEqual(mask.mode, "L")
                self.assertEqual(mask.getpixel((15, 15)), 255)
                self.assertEqual(mask.getpixel((0, 0)), 0)
                histogram = mask.histogram()
                self.assertGreater(histogram[0], 0)
                self.assertGreater(histogram[255], 0)
                self.assertEqual(sum(histogram[1:255]), 0)

    def test_selected_frame_is_locked_to_next_scene_and_active_clip_is_a_derivative(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            previous = planner.Scene(id="previous", hero_clip="", title="Rain")
            following = planner.Scene(id="following", title="The door", continuity_mode="extend")
            plan = planner.CinematicPlan(scenes=[previous, following])
            project = jobs.Project({
                "id": "trim-apply", "settings": {**jobs.DEFAULT_SETTINGS, "rolling_backups": False},
                "plan": plan.model_dump(by_alias=True), "scene_state": {},
            })
            project.set_plan(plan)
            source = Path(directory) / "original.mp4"
            source.write_bytes(b"untouched source")
            active_plan = project.plan
            active_plan.scenes[0].hero_clip = str(source)
            project.set_plan(active_plan)
            candidate_path = Path(directory) / "candidate.png"
            Image.new("RGB", (4, 4), "white").save(candidate_path)

            def fake_trim(_source, output, _timestamp, _fps):
                Path(output).write_bytes(b"trimmed derivative")
                return Path(output)

            with patch.object(jobs, "trim_video_before_extend", side_effect=fake_trim):
                result = filmmaking.use_trimmed_frame_as_continuity(
                    project, "previous", "following",
                    {"path": str(candidate_path), "timestamp": 4.0, "fps": 24.0},
                )
            self.assertEqual(source.read_bytes(), b"untouched source")
            self.assertEqual(Path(result["trimmed_clip"]).read_bytes(), b"trimmed derivative")
            self.assertEqual(
                project.state("following")["continuity_first_frame"],
                result["first_frame"],
            )
            self.assertEqual(Path(result["first_frame"]).read_bytes(), candidate_path.read_bytes())

    def test_screenplay_mode_run_plan_uses_fountain_and_applies_free_tiers(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(jobs, "STUDIO_ROOT", Path(directory)):
            project = jobs.Project({
                "id": "screenplay-run", "idea": "A key changes hands",
                "settings": {
                    **jobs.DEFAULT_SETTINGS, "production_mode": "cinema_screenplay",
                    "scene_count": 8, "scene_duration": 8.0, "target_duration": 64.0,
                    "rolling_backups": False,
                },
                "plan": None, "scene_state": {}, "job": {"status": "idle"},
            })
            jobs.run_plan(
                project, threading.Event(),
                script="INT. STATION - NIGHT\nA silver key changes hands.\n\nADA\nTake it.\n",
            )
            plan = project.plan
            self.assertEqual(len(plan.scenes), 5)
            self.assertEqual(sum(scene.shot_tier == 1 for scene in plan.scenes), 2)
            self.assertTrue(all(not scene.narration for scene in plan.scenes))
            self.assertTrue(all(scene.source == "flow_manual"
                                for scene in plan.scenes if scene.shot_tier == 1))

    def test_comfy_first_frame_binding_preserves_other_image_inputs(self):
        workflow = {
            "base": {"class_type": "LoadImage", "inputs": {"image": "base.png"}},
            "start": {"class_type": "StartFrame", "inputs": {"first_frame": "old.png"}},
        }
        patched = comfyui_bridge._patch_first_frame(workflow, "picked.png")
        self.assertEqual(patched["base"]["inputs"]["image"], "base.png")
        self.assertEqual(patched["start"]["inputs"]["first_frame"], "picked.png")
        self.assertEqual(workflow["start"]["inputs"]["first_frame"], "old.png")

    def test_mask_binding_does_not_replace_multiple_source_image_loaders(self):
        workflow = {
            "base": {"class_type": "LoadImage", "inputs": {"image": "source.png"}},
            "reference": {"class_type": "LoadImage", "inputs": {"image": "reference.png"}},
        }
        with self.assertRaisesRegex(ValueError, "multiple generic image loaders"):
            comfyui_bridge._patch_media(workflow, "mask.png", "mask")
        self.assertEqual(workflow["base"]["inputs"]["image"], "source.png")


if __name__ == "__main__":
    unittest.main()
