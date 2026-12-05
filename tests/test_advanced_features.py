import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tubeforge import advanced_features, jobs


class AdvancedFeatureTests(unittest.TestCase):
    def test_outpaint_canvas_expands_without_stretching(self):
        vertical = advanced_features.calculate_outpaint_canvas(
            1920, 1080, "16:9 to 9:16", subject_x=0.5, subject_y=0.5,
        )
        self.assertFalse(vertical["stretch"])
        self.assertGreaterEqual(vertical["canvas"][1], 1080)
        portrait_to_landscape = advanced_features.calculate_outpaint_canvas(
            1080, 1920, "9:16 to 16:9", subject_x=0.5, subject_y=0.5,
        )
        self.assertGreaterEqual(portrait_to_landscape["canvas"][0], 1080)
        self.assertFalse(portrait_to_landscape["stretch"])

    def test_motion_interpolation_is_bounded_and_smooth(self):
        path = advanced_features.interpolate_motion_keyframes(
            [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}],
            5,
            "bezier",
        )
        self.assertEqual(len(path), 5)
        self.assertEqual(path[0], {"x": 0.0, "y": 0.5})
        self.assertEqual(path[-1], {"x": 1.0, "y": 0.5})
        self.assertTrue(all(0 <= point["x"] <= 1 for point in path))

    def test_motion_template_persists_and_rejects_empty_name(self):
        with tempfile.TemporaryDirectory() as directory:
            project = jobs.Project({
                "id": "advanced-test", "data": {}, "settings": {"rolling_backups": False},
                "plan": None, "scene_state": {}, "rev": 0,
            })
            with patch.object(jobs, "STUDIO_ROOT", Path(directory)):
                project.dir.mkdir(parents=True, exist_ok=True)
                template = advanced_features.save_motion_template(
                    project, "Hero tracking", [{"x": 0.2, "y": 0.5}, {"x": 0.8, "y": 0.5}],
                    "tracking",
                )
                self.assertEqual(template["name"], "Hero tracking")
                self.assertEqual(project.data["motion_path_templates"][0]["id"], template["id"])
                with self.assertRaisesRegex(ValueError, "name is required"):
                    advanced_features.save_motion_template(project, "", [])

    def test_edit_versions_preserve_source_and_support_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            project = jobs.Project({
                "id": "advanced-test", "settings": {"rolling_backups": False},
                "plan": None, "scene_state": {}, "rev": 0,
            })
            with patch.object(jobs, "STUDIO_ROOT", root):
                project.dir.mkdir(parents=True, exist_ok=True)
                edit = advanced_features.create_edit_version(
                    project, "scene-1", source, "remove", "Remove the box",
                )
                approved = advanced_features.approve_edit_version(
                    project, "scene-1", edit["id"],
                )
                self.assertTrue(approved["approved"])
                self.assertEqual(advanced_features.restore_edit_source(project, "scene-1"), str(source))
                self.assertEqual(project.state("scene-1")["advanced_edit_history"][0]["source"], str(source))

    def test_performance_plan_requires_real_person_consent(self):
        with self.assertRaisesRegex(ValueError, "consent"):
            advanced_features.performance_animation_plan(
                {"name": "Ada"}, {"real_person": True}, consent_acknowledged=False,
            )
        plan = advanced_features.performance_animation_plan(
            {"name": "Ada"}, {"real_person": True}, consent_acknowledged=True,
        )
        self.assertTrue(plan["consent"])

    def test_multiclip_plan_preserves_original_order_and_outputs(self):
        plan = advanced_features.plan_multiclip_edit(
            ["scene-2", "scene-1"], "Make all clips rainy and emotional.",
        )
        self.assertEqual(plan["scene_ids"], ["scene-2", "scene-1"])
        self.assertTrue(plan["preserve_originals"])

    def test_enhancement_presets_are_explicit_and_not_expensive_by_default(self):
        spec = advanced_features.enhancement_filter("Natural cinematic")
        self.assertIn("hqdn3d", spec["ffmpeg_filter"])
        self.assertFalse(spec["settings"]["upscale"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            advanced_features.enhancement_filter("Unknown")


if __name__ == "__main__":
    unittest.main()
