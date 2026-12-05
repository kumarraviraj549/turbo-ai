import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from tubeforge import export_presets


class ExportPresetTests(unittest.TestCase):
    def test_versioned_preset_data_is_valid_and_has_all_platforms(self):
        presets = export_presets.load_presets()
        self.assertEqual(len(presets), 7)
        self.assertIn("youtube-shorts", presets)
        self.assertEqual(presets["x"].last_reviewed.isoformat(), "2026-12-05")

    def test_schema_rejects_dimensions_that_do_not_match_aspect_ratio(self):
        raw = json.loads(export_presets.PRESET_FILE.read_text(encoding="utf-8"))["presets"][0]
        raw["width"] = 100
        with self.assertRaises(ValidationError):
            export_presets.ExportPreset.model_validate(raw)

    def test_metadata_trims_title_description_and_hashtag_count(self):
        preset = export_presets.load_presets()["x"]
        result = export_presets.trim_metadata("T" * 100, "D" * 500, ["one", "#two", "three"], preset)
        self.assertEqual(len(result["title"]), preset.title_char_limit)
        self.assertLessEqual(len(result["description"]), preset.description_char_limit)
        self.assertEqual(result["hashtags"], ["one", "two"])

    def test_validator_warns_for_duration_ratio_and_size(self):
        preset = export_presets.load_presets()["youtube-shorts"]
        probe = {"format": {"duration": "181", "size": str(preset.max_file_size_bytes + 1)},
                 "streams": [{"codec_type": "video", "width": 1920, "height": 1080}]}
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "clip.mp4"
            path.write_bytes(b"clip")
            with patch.object(export_presets, "_probe", return_value=probe):
                warnings = export_presets.validate_export(path, preset)
        self.assertTrue(any("Duration" in warning for warning in warnings))
        self.assertTrue(any("File size" in warning for warning in warnings))
        self.assertTrue(any("Aspect ratio" in warning for warning in warnings))

    def test_validator_reports_captions_outside_safe_zone(self):
        preset = export_presets.load_presets()["youtube-shorts"]
        probe = {"format": {"duration": "1", "size": "10"},
                 "streams": [{"codec_type": "video", "width": 1080, "height": 1920}]}
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "clip.mp4"
            path.write_bytes(b"clip")
            with patch.object(export_presets, "_probe", return_value=probe):
                warnings = export_presets.validate_export(path, preset, [(0, 0, 500, 300)])
        self.assertTrue(any("safe zone" in warning for warning in warnings))

    def test_selected_exports_continue_after_a_preset_failure(self):
        project = SimpleNamespace(data={"exports": {}}, save=lambda: None)
        results = [{"video": "unused.mp4", "metadata": {}, "warnings": [], "cached": False}]
        progress = []
        with patch.object(export_presets, "export_one",
                          side_effect=[RuntimeError("encode failed"), results[0]]):
            with self.assertRaisesRegex(RuntimeError, "YouTube: encode failed"):
                export_presets.export_selected(
                    project, ["youtube", "x"], "crop", lambda: False,
                    lambda value, stage: progress.append((value, stage)),
                )
        self.assertEqual(project.data["exports"]["youtube"]["status"], "error")
        self.assertEqual(project.data["exports"]["x"]["status"], "done")
        self.assertEqual(progress[-1][0], 1.0)

    def test_ffmpeg_command_builds_center_crop_blur_captions_and_loudness(self):
        preset = export_presets.load_presets()["youtube-shorts"]
        crop = export_presets.build_ffmpeg_command(Path("in.mp4"), Path("out.mp4"), preset)
        self.assertIn("crop=1080:1920", crop[crop.index("-vf") + 1])
        self.assertIn("loudnorm=I=-14.0", " ".join(crop))
        with tempfile.TemporaryDirectory() as temp_dir:
            captions = Path(temp_dir) / "captions.ass"
            captions.write_text("[Script Info]\n", encoding="utf-8")
            blur = export_presets.build_ffmpeg_command(
                Path("in.mp4"), Path("out.mp4"), preset, captions, fit="blur",
            )
        self.assertIn("-filter_complex", blur)
        self.assertIn("gblur=sigma=24", " ".join(blur))
        self.assertIn("captions.ass", " ".join(blur))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe unavailable")
    def test_exporter_renders_tiny_clip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "tiny.mp4"
            command = [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-t", "1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source),
            ]
            created = subprocess.run(command, capture_output=True, text=True)
            if created.returncode:
                self.skipTest(f"FFmpeg cannot generate the integration clip: {created.stderr[-200:]}")
            preset = export_presets.load_presets()["youtube-shorts"].model_copy(
                update={"width": 180, "height": 320},
            )
            project = SimpleNamespace(
                id="tiny-project",
                dir=root,
                data={"outputs": {"video": str(source), "duration": 1.0}},
                settings={"youtube_contains_synthetic_media": False},
                plan=None,
            )
            result = export_presets.export_one(project, preset)
            self.assertTrue(Path(result["video"]).is_file())
            info = export_presets._probe(Path(result["video"]))
            video_stream = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
            self.assertEqual((video_stream["width"], video_stream["height"]), (180, 320))


if __name__ == "__main__":
    unittest.main()
