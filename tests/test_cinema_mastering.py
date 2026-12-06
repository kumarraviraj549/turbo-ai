import hashlib
import json
import tempfile
import unittest
import uuid
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tubeforge import audio, jobs, planner, render


class CinemaMasteringTests(unittest.TestCase):
    def test_j_and_l_cut_timing_clamps_against_previous_dialogue(self):
        start, end = audio.scene_audio_timing(
            5.0, lead_in=0.8, trail_out=0.6, dialogue_duration=2.0,
            previous_dialogue_end=4.5,
        )
        self.assertAlmostEqual(start, 4.53)
        self.assertAlmostEqual(end, 7.13)

        first_start, _ = audio.scene_audio_timing(0.2, 1.0, 0.0, 1.0)
        self.assertEqual(first_start, 0.0)

        scene = planner.Scene(
            duration=1.0, audio_lead_in_sec=0.3, audio_trail_out_sec=0.8,
        )
        self.assertAlmostEqual(jobs.scene_length(None, scene, [{"offset": 0.0, "duration": 3.0}], 0.2), 2.45)

    def test_procedural_ir_is_deterministic_and_filter_falls_back(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ir = audio.generate_impulse_response("small_room", Path(temp_dir))
            first_hash = hashlib.sha256(ir.read_bytes()).hexdigest()
            repeated = audio.generate_impulse_response("small_room", Path(temp_dir))
            second_hash = hashlib.sha256(repeated.read_bytes()).hexdigest()
            with wave.open(str(ir), "rb") as wav:
                self.assertEqual(wav.getnchannels(), 2)
                self.assertGreater(wav.getnframes(), 1000)
        self.assertEqual(first_hash, second_hash)
        self.assertEqual(audio.acoustic_filter("large_hall", afir_available=True), "afir=dry=1:wet=0.18")
        self.assertIn("aecho", audio.acoustic_filter("large_hall", afir_available=False))
        self.assertIn("3400", audio.acoustic_filter("phone_call", afir_available=False))
        self.assertEqual(audio.acoustic_filter("large_hall", False, False), "anull")
        self.assertEqual(audio.acoustic_filter("phone_call", False, False, False), "anull")

    def test_reinhard_lab_match_moves_source_statistics_toward_reference(self):
        source = np.full((32, 32, 3), [90, 110, 150], dtype=np.uint8)
        source[::2, ::2] = [120, 130, 170]
        reference = np.full((32, 32, 3), [150, 100, 80], dtype=np.uint8)
        reference[::2, ::2] = [180, 125, 100]

        matched = render.match_lab_colors(source, reference, strength=1.0)
        source_mean = render._rgb_to_lab(source).reshape(-1, 3).mean(axis=0)
        reference_mean = render._rgb_to_lab(reference).reshape(-1, 3).mean(axis=0)
        matched_mean = render._rgb_to_lab(matched).reshape(-1, 3).mean(axis=0)
        self.assertLess(np.linalg.norm(matched_mean - reference_mean),
                        np.linalg.norm(source_mean - reference_mean))
        np.testing.assert_array_equal(render.match_lab_colors(source, reference, 0.0), source)

    def test_color_finish_parameters_invalidate_scene_render_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            reference = Path(temp_dir) / "reference.png"
            source.write_bytes(b"source")
            reference.write_bytes(b"reference-a")
            base = render.SceneRenderSpec(
                out_path=Path(temp_dir) / "out.mp4", width=64, height=64, fps=24,
                duration=1.0, source_type="image", source_path=source,
            )
            color_changed = render.SceneRenderSpec(
                **{**base.__dict__, "color_match_strength": 0.9},
            )
            film_changed = render.SceneRenderSpec(
                **{**base.__dict__, "film_emulation": False},
            )
            fingerprint = jobs.spec_fingerprint(base)
            self.assertNotEqual(fingerprint, jobs.spec_fingerprint(color_changed))
            self.assertNotEqual(fingerprint, jobs.spec_fingerprint(film_changed))
            with_reference = render.SceneRenderSpec(
                **{**base.__dict__, "color_reference_path": reference},
            )
            first_reference_fingerprint = jobs.spec_fingerprint(with_reference)
            reference.write_bytes(b"reference-b")
            self.assertNotEqual(first_reference_fingerprint, jobs.spec_fingerprint(with_reference))

    def test_legacy_project_loads_with_new_audio_defaults(self):
        project_id = f"legacy-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_dir = root / project_id
            project_dir.mkdir()
            (project_dir / "project.json").write_text(json.dumps({
                "id": project_id,
                "settings": {},
                "plan": {
                    "title": "Old project",
                    "scenes": [{"id": "old-scene", "title": "Old scene", "duration": 4.0}],
                },
                "scene_state": {},
                "logs": [],
            }), encoding="utf-8")
            with patch.object(jobs, "STUDIO_ROOT", root):
                project = jobs.load_project(project_id)
                self.assertIsNotNone(project)
                scene = project.plan.scenes[0]
                self.assertEqual(scene.audio_lead_in_sec, 0.0)
                self.assertEqual(scene.audio_trail_out_sec, 0.0)
                self.assertEqual(scene.room_tone_db, 0.0)
                self.assertEqual(scene.stereo_pan, 0.0)
                self.assertEqual(scene.acoustic_space, "auto")
            with jobs._OPEN_LOCK:
                jobs._OPEN.pop(project_id, None)

    def test_render_spec_uses_environment_visual_description_for_acoustics(self):
        project_id = f"environment-spec-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scene = planner.Scene(
                id="scene", title="Inside the heart", environment="Heart chamber", duration=4,
            )
            plan = planner.CinematicPlan(
                environments=[planner.Environment(
                    name="Heart chamber", look="Cave-like muscular chamber",
                    background_elements=["Pulsing cellular walls"], props=["Floating platelets"],
                )],
                scenes=[scene],
            )
            project = jobs.Project({
                "id": project_id, "settings": {**jobs.DEFAULT_SETTINGS, "encoding_mode": "cpu"},
                "plan": plan.model_dump(by_alias=True), "scene_state": {},
            })
            with patch.object(jobs, "STUDIO_ROOT", root):
                with patch.object(jobs.audio, "suggest_acoustic_space",
                                  wraps=audio.suggest_acoustic_space) as suggest_space:
                    jobs.render_spec(project, scene, 0, "image", root / "scene.jpg", 4.0, [])
        suggest_space.assert_called_once()
        self.assertIn("Cave-like muscular chamber", suggest_space.call_args.args[0])

    def test_frequency_aware_ducking_reduces_presence_band_during_voice(self):
        sample_count = audio.SR
        time_axis = np.arange(sample_count, dtype=np.float32) / audio.SR
        music = np.column_stack((
            np.sin(2 * np.pi * 2000 * time_axis) + np.sin(2 * np.pi * 300 * time_axis),
            np.sin(2 * np.pi * 2000 * time_axis) + np.sin(2 * np.pi * 300 * time_axis),
        )).astype(np.float32)
        voice = np.full_like(music, 0.1)
        result = audio.apply_presence_ducking(music, voice, attenuation_db=-6.0)
        before = np.abs(np.fft.rfft(music[:, 0]))
        after = np.abs(np.fft.rfft(result[:, 0]))
        frequencies = np.fft.rfftfreq(sample_count, d=1.0 / audio.SR)
        voice_band = (frequencies >= 1000) & (frequencies <= 4000)
        bass_band = (frequencies >= 200) & (frequencies <= 500)
        self.assertLess(after[voice_band].sum(), before[voice_band].sum() * 0.7)
        self.assertAlmostEqual(after[bass_band].sum() / before[bass_band].sum(), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
