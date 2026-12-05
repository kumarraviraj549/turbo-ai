import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from tubeforge import alignment, jobs, localization, llm, planner


def _plan():
    return planner.CinematicPlan(
        title="A small story",
        youtube_title="A small story",
        youtube_description="A short description",
        tags=["story"],
        scenes=[planner.Scene(
            id="scene-1", title="The beginning", chapter="Chapter 1",
            narration="A story begins.", overlay_text="The beginning",
            dialogue=[{"speaker": "Mira", "line": "We should go."}],
            duration=5.0,
        )],
        characters=[planner.Character(name="Mira", voice="female, warm")],
    )


def _localization_project():
    return jobs.Project({
        "id": "localization-test",
        "idea": "Test",
        "settings": dict(jobs.DEFAULT_SETTINGS),
        "plan": _plan().model_dump(by_alias=True),
        "scene_state": {"scene-1": {}},
        "localization": {
            "source_project_id": "source-project",
            "target_language": "Spanish",
            "source_language": "English",
            "stage": "translation_pending",
        },
        "target_language": "Spanish",
        "visualBible": {},
        "outputs": {},
    })


class LocalizationTests(unittest.TestCase):
    def test_localized_project_link_validates_parent_and_language(self):
        link = localization.LocalizedProjectLink(
            source_project_id="source_123",
            target_language="Spanish",
            source_language="English",
        )
        self.assertEqual(link.source_project_id, "source_123")
        with self.assertRaises(ValidationError):
            localization.LocalizedProjectLink(
                source_project_id="../source", target_language="Spanish", source_language="English",
            )
        with self.assertRaises(ValidationError):
            localization.LocalizedProjectLink(
                source_project_id="source", target_language="Spanish", source_language="English",
                unexpected=True,
            )
        with self.assertRaises(ValidationError):
            localization.LocalizedProjectLink(
                source_project_id="source", target_language="Unsupported", source_language="English",
            )

    def test_child_reuses_visual_asset_and_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(jobs, "STUDIO_ROOT", Path(temp_dir)), \
                patch.dict(jobs._OPEN, {}, clear=True):
            source = jobs.create_project("Localization source")
            source.set_plan(_plan())
            source_asset = source.scene_dir("scene-1") / "source.jpg"
            source_asset.write_bytes(b"shared image bytes")
            final_video = source.dir / "final.mp4"
            final_video.write_bytes(b"source video")
            source_srt = source.dir / "source.srt"
            source_srt.write_text("source captions", encoding="utf-8")
            source.data["scene_state"] = {
                "scene-1": {"image": str(source_asset), "image_fp": "unchanged-image-fingerprint"},
            }
            source.data["outputs"] = {"video": str(final_video), "srt": str(source_srt)}
            source.data.update({
                "alignment_word_count": 8, "visual_beats": [{"text": "source language"}],
                "beat_mode": "source-mode", "post_render_qa": {"status": "pass"},
            })
            source.save()
            source_json = (source.dir / "project.json").read_bytes()
            jobs._OPEN.pop(source.id, None)

            child = localization.create_localized_project(source.id, "Spanish", include_source_subtitles=True)

            self.assertEqual(child.data["source_project_id"], source.id)
            self.assertEqual(child.data["localization"]["target_language"], "Spanish")
            self.assertTrue(child.settings["youtube_contains_synthetic_media"])
            self.assertFalse(child.settings["youtube_disclosure_user_set"])
            child_asset = Path(child.state("scene-1")["image"])
            self.assertNotEqual(child_asset, source_asset)
            self.assertEqual(child_asset.read_bytes(), source_asset.read_bytes())
            self.assertEqual(child.state("scene-1")["image_fp"], "unchanged-image-fingerprint")
            self.assertTrue(child.data["localization"]["source_subtitles_included"])
            self.assertNotIn("alignment_word_count", child.data)
            self.assertNotIn("visual_beats", child.data)
            self.assertNotIn("post_render_qa", child.data)
            self.assertEqual(Path(child.data["outputs"]["source_srt"]).read_text(encoding="utf-8"), "source captions")
            self.assertEqual((source.dir / "project.json").read_bytes(), source_json)
            self.assertEqual(source_asset.read_bytes(), b"shared image bytes")

    def test_translation_uses_mocked_free_route_and_preserves_scene_and_speaker_ids(self):
        project = _localization_project()
        calls = []

        def fake_translation(_system, user, **kwargs):
            payload = json.loads(user)
            calls.append(kwargs)
            if "scene_id" in payload:
                scene = payload
                return ({
                    "scene": {
                        "scene_id": scene["scene_id"], "title": "El comienzo", "chapter": "Capítulo 1",
                        "narration": "Comienza una historia.", "overlay_text": "El comienzo",
                        "dialogue": [{"speaker": "Mira", "line": "Deberíamos ir."}],
                    }
                }, "openrouter/test:free")
            return ({
                "metadata": {
                    "title": "Una pequeña historia", "youtube_title": "Una pequeña historia",
                    "youtube_description": "Una descripción breve", "tags": ["historia"],
                }
            }, "openrouter/test:free")

        with patch.object(localization.llm, "complete_json", side_effect=fake_translation), \
                patch.object(localization.cache, "get_json", return_value=None), \
                patch.object(localization.cache, "put_json"):
            draft = localization.translate_project(project, ["Mira"], route="free")

        self.assertTrue(draft["machine_translation_draft"])
        self.assertEqual(draft["scenes"]["scene-1"]["scene_id"], "scene-1")
        self.assertEqual(draft["scenes"]["scene-1"]["dialogue"][0]["speaker"], "Mira")
        self.assertEqual(draft["scenes"]["scene-1"]["dialogue"][0]["line"], "Deberíamos ir.")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call["provider_order"] == ["openrouter"] for call in calls))

    def test_automatic_translation_requires_explicit_metered_approval(self):
        with patch.object(localization.llm, "complete_json") as complete:
            with self.assertRaises(PermissionError):
                localization._call_translation("system", {}, "automatic", False)
        complete.assert_not_called()

    def test_explicit_free_provider_order_does_not_fall_through(self):
        calls = []

        def caller(provider):
            def invoke(*_args):
                calls.append(provider)
                return '{"ok": true}'
            return invoke

        with patch.object(llm, "_backend_models", return_value=["free-model"]), \
                patch.object(llm, "_CALLERS", {
                    "openrouter": caller("openrouter"),
                    "groq": caller("groq"),
                    "gemini": caller("gemini"),
                }):
            data, _ = llm.complete_json(
                "system", "user", provider_order=["openrouter"], use_cache=False,
            )
        self.assertEqual(data, {"ok": True})
        self.assertEqual(calls, ["openrouter"])

    def test_timing_adjustment_expands_scene_and_warns_when_renderer_limit_is_exceeded(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(jobs, "STUDIO_ROOT", Path(temp_dir)):
            project = _localization_project()
            project.state("scene-1")["voice_parts"] = [{"offset": 0.0, "duration": 10.0}]
            warnings = localization.adjust_timing(project)
            self.assertGreaterEqual(
                project.plan.scenes[0].duration,
                10.0 + jobs.LEAD_IN + jobs.TAIL,
            )
            self.assertEqual(warnings, [])

            project.state("scene-1")["voice_parts"] = [{"offset": 0.0, "duration": 36.0}]
            warnings = localization.adjust_timing(project)
            self.assertTrue(any("beyond the 30s scene limit" in warning for warning in warnings))
            self.assertLessEqual(project.plan.scenes[0].duration, 30.0)

    def test_timing_adjustment_uses_synthetic_per_scene_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(jobs, "STUDIO_ROOT", Path(temp_dir)):
            project = _localization_project()
            warnings = localization.adjust_timing(project, [
                {"scene_id": "scene-1", "start": 0.4, "end": 11.0, "word": "translated"},
            ])
            self.assertGreaterEqual(
                project.plan.scenes[0].duration,
                11.0 + jobs.TAIL,
            )
            self.assertEqual(warnings, [])

    def test_audio_generation_cannot_start_before_translation_is_approved(self):
        project = _localization_project()
        project.settings["voice_engine"] = "kokoro"
        event = type("Event", (), {"is_set": staticmethod(lambda: False)})()
        with patch.object(jobs, "ensure_voice") as synthesize:
            with self.assertRaisesRegex(ValueError, "Approve the translation"):
                localization.generate_localized_audio(project, event)
        synthesize.assert_not_called()

    def test_hosted_audio_generation_requires_explicit_approval(self):
        project = _localization_project()
        project.data["localization"]["stage"] = "translation_approved"
        project.settings["voice_engine"] = "sarvam"
        event = type("Event", (), {"is_set": staticmethod(lambda: False)})()
        with patch.object(jobs, "ensure_voice") as synthesize:
            with self.assertRaises(PermissionError):
                localization.generate_localized_audio(project, event)
        synthesize.assert_not_called()

    def test_font_coverage_reports_replacement_glyphs(self):
        class FakeMask(bytes):
            def tobytes(self):
                return bytes(self)

        class FakeFont:
            @staticmethod
            def getmask(char):
                return FakeMask(b"replacement" if char in ("\ufffd", "Ω") else b"glyph")

        with tempfile.TemporaryDirectory() as temp_dir:
            font_path = Path(temp_dir) / "fake.ttf"
            font_path.write_bytes(b"")
            with patch.object(localization, "_available_font_path", return_value=font_path), \
                    patch("PIL.ImageFont.truetype", return_value=FakeFont()):
                warnings = localization.font_coverage_warnings("AΩ")
        self.assertTrue(any("Ω" in warning for warning in warnings))

    def test_localized_alignment_uses_local_whisper_cache_namespace(self):
        words = [{"word": "hola", "start": 0.0, "end": 0.4}]
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "audio.wav"
            audio_path.write_bytes(b"synthetic audio")
            project_dir = Path(temp_dir) / "project"
            with patch.object(alignment, "audio_sha256", return_value="abc123"), \
                    patch.object(alignment, "_local_transcribe", return_value=words) as local_transcribe, \
                    patch.object(alignment, "transcribe") as remote_transcribe:
                result = alignment.align_project_audio(
                    audio_path, project_dir, language="es", local_only=True,
                )
            self.assertEqual(result, words)
            local_transcribe.assert_called_once()
            remote_transcribe.assert_not_called()
            expected_hash = hashlib.sha256(b"local-whisper-v1:abc123").hexdigest()
            self.assertEqual((project_dir / "alignment.sha256").read_text(encoding="ascii"), expected_hash)


if __name__ == "__main__":
    unittest.main()
