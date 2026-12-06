import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tubeforge import ai_music_director, jobs, planner


def _project(directory):
    plan = planner.CinematicPlan(
        title="A Quiet Harbor",
        logline="A child returns to a peaceful harbor and finds hope.",
        genre="Family documentary",
        storyline="A gentle journey through a fishing town.",
        ending="The harbor is calm and the family is reunited.",
        music_mood="emotional",
        scenes=[
            planner.Scene(id="scene-1", title="Opening", purpose="establishing", duration=5),
            planner.Scene(id="scene-2", title="Exploration", purpose="exploration", duration=6),
            planner.Scene(id="scene-3", title="Ending", purpose="reunion", duration=5),
        ],
    )
    project = jobs.Project({
        "id": "music-test",
        "settings": {"rolling_backups": False, "target_duration": 16.0},
        "plan": plan.model_dump(by_alias=True),
        "scene_state": {},
        "rev": 0,
        "logs": [],
    })
    project.set_plan(plan)
    return project


class AIMusicDirectorTests(unittest.TestCase):
    def test_briefs_differ_for_different_stories(self):
        with tempfile.TemporaryDirectory() as directory:
            project = _project(directory)
            warm = ai_music_director.create_music_brief(project)
            project.data["plan"]["title"] = "The Last Blackout"
            project.data["plan"]["logline"] = "A dangerous survival mission during a city-wide blackout."
            project.data["plan"]["genre"] = "Horror thriller"
            project.data["plan"]["storyline"] = "An investigation follows a threat through dark streets."
            tense = ai_music_director.create_music_brief(project)
            self.assertNotEqual(warm["story_digest"], tense["story_digest"])
            self.assertNotEqual(warm["prompt"], tense["prompt"])
            self.assertIn("no copyrighted melodies", warm["prompt"])

    def test_scene_arrangement_matches_every_scene_and_preserves_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            project = _project(directory)
            brief = ai_music_director.create_music_brief(project)
            arrangement = ai_music_director.create_scene_arrangement(project, brief)
            self.assertEqual(len(arrangement["sections"]), 3)
            self.assertEqual(arrangement["sections"][0]["section"], "opening")
            self.assertEqual(arrangement["sections"][-1]["section"], "ending")
            self.assertTrue(all(section["duck_to_narration"] for section in arrangement["sections"]))

    def test_exact_duplicate_is_detected_and_revision_changes_characteristics(self):
        brief = {
            "id": "brief-a", "key": "C major", "tempo": 82,
            "rhythm": "gentle pulse", "instrument_density": 0.55,
            "chord_progression": ["I", "vi", "IV", "V"],
            "main_melody": "original motif",
        }
        left = {"audio_hash": "abc", "perceptual_fingerprint": "1010",
                "metadata": ai_music_director.metadata_fingerprint(brief)}
        right = {"audio_hash": "abc", "perceptual_fingerprint": "1010",
                 "metadata": ai_music_director.metadata_fingerprint(brief)}
        comparison = ai_music_director.compare_tracks(left, right)
        self.assertTrue(comparison["checks"]["exact_audio"])
        revised = ai_music_director.revise_brief_after_similarity(brief, 2)
        self.assertNotEqual(revised["tempo"], brief["tempo"])
        self.assertNotEqual(revised["key"], brief["key"])
        self.assertNotEqual(revised["chord_progression"], brief["chord_progression"])

    def test_similarity_report_never_guarantees_mathematical_uniqueness(self):
        with tempfile.TemporaryDirectory() as directory:
            db_root = Path(directory)
            candidate = {
                "project_id": "project-a",
                "audio_hash": "candidate",
                "perceptual_fingerprint": "1010",
                "metadata": {"melodic_fingerprint": "melody", "chord_progression": ["I", "IV"],
                             "rhythm_fingerprint": "rhythm", "tempo": 82},
            }
            database = {"version": 1, "tracks": [{
                "project_id": "project-b",
                "track_id": "track-b",
                "audio_hash": "other",
                "perceptual_fingerprint": "1011",
                "metadata": candidate["metadata"],
            }]}
            with patch.object(ai_music_director, "STUDIO_ROOT", db_root), \
                 patch.object(ai_music_director, "load_uniqueness_db", return_value=database):
                result = ai_music_director.check_uniqueness(candidate, threshold=0.82)
                self.assertFalse(result["approved"])
                self.assertIn("not a mathematical", result["warning"])

    def test_mastering_report_labels_clip_and_high_harshness(self):
        analysis = {
            "true_peak": 1.0, "clipping": True, "dynamic_range_db": 2.0,
            "harshness": 0.5, "rms_db": -20.0,
            "frequency_balance": {"low_energy": 1.0, "high_energy": 1.0},
        }
        with patch.object(ai_music_director, "analyze_audio", return_value=analysis):
            report = ai_music_director.analyze_mastering(Path("missing.wav"))
            self.assertEqual(report["status"], "review")
            self.assertGreaterEqual(len(report["issues"]), 3)

    def test_audio_analysis_handles_sample_count_not_divisible_by_100(self):
        samples = np.ones((1001, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"audio")
            with patch.object(ai_music_director.audio, "decode", return_value=samples):
                result = ai_music_director.analyze_audio(path)

        self.assertEqual(result["dynamic_range_db"], 0.0)


if __name__ == "__main__":
    unittest.main()
