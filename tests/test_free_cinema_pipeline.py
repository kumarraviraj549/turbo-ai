import base64
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from tubeforge import audio, comfyui_bridge, images, jobs, planner, quality, render
from workers import neural_finish_worker


def _image_bytes():
    import io

    buffer = io.BytesIO()
    Image.effect_noise((96, 96), 80).convert("RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


class FreeCinemaPipelineTests(unittest.TestCase):
    def test_face_identity_uses_cosine_similarity_against_character_reference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scene_image, character_image = root / "scene.jpg", root / "character.jpg"
            scene_image.write_bytes(b"scene")
            character_image.write_bytes(b"character")

            def embeddings(path, _analyzer):
                return ([np.asarray([1.0, 0.0], dtype=np.float32)] if path == scene_image else
                        [np.asarray([0.8, 0.6], dtype=np.float32)])

            with patch.object(quality, "face_identity_status", return_value={"available": True}), \
                    patch.object(quality, "_face_embeddings", side_effect=embeddings):
                result = quality.verify_face_identity(
                    scene_image, {"Mira": [character_image]}, min_similarity=0.75, analyzer=object(),
                )
        self.assertEqual(result["status"], "passed")
        self.assertAlmostEqual(result["characters"][0]["similarity"], 0.8, places=3)

    def test_face_drift_retries_with_deterministic_seeds_and_records_qa(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_root = root / "projects"
            reference = root / "mira.jpg"
            reference.write_bytes(_image_bytes())
            settings = {
                **jobs.DEFAULT_SETTINGS, "face_identity_qa": True, "image_engine": "auto",
                "allow_stock": False, "char_refs": {"Mira": str(reference)},
            }
            project = jobs.Project({
                "id": "identity-retry-test", "idea": "A story", "settings": settings,
                "visualBible": jobs._default_visual_bible("identity-retry-test"),
                "plan": None, "scene_state": {}, "logs": [],
            })
            scene = planner.Scene(id="identity-scene", title="Mira", characters=["Mira"], image_prompt="Mira in rain")
            project.set_plan(planner.CinematicPlan(
                characters=[planner.Character(name="Mira", look="red coat")], scenes=[scene],
            ))
            project.state(scene.id)["seed"] = 19
            seeds = []

            def generate(_prompt, out_path, width, height, **kwargs):
                seeds.append(kwargs["seed"])
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_bytes(_image_bytes())
                return images.ImageResult(Path(out_path), "cf_flux1_schnell", "flux-1-schnell", width, height)

            checks = [
                {"status": "drift", "checked": True, "characters": [
                    {"character": "Mira", "similarity": 0.31, "passed": False},
                ]},
                {"status": "passed", "checked": True, "characters": [
                    {"character": "Mira", "similarity": 0.81, "passed": True},
                ]},
            ]
            with patch.object(jobs, "STUDIO_ROOT", project_root), \
                    patch.object(jobs, "render_size", return_value=(96, 96, (96, 96))), \
                    patch.object(images, "generate_image", side_effect=generate), \
                    patch.object(quality, "verify_face_identity", side_effect=checks):
                output = jobs.ensure_image(project, scene, lambda _message: None)
            self.assertTrue(output.is_file())
            self.assertEqual(seeds, [19, 7938])
            report = project.state(scene.id)["face_identity_qa"]
            self.assertEqual(report["status"], "passed")
            self.assertEqual([item["seed"] for item in report["attempts"]], [19, 7938])

    def test_comfyui_preset_discovery_checks_installed_nodes_and_model_choices(self):
        nodes = ["PulidFluxModelLoader", "ApplyPulidFlux"]
        workflow = {
            "1": {"class_type": nodes[0], "inputs": {"model": "pulid.safetensors"}},
            "2": {"class_type": nodes[1], "inputs": {}},
        }
        object_info = {
            nodes[0]: {"input": {"required": {"model": [["pulid.safetensors"]]}}},
            nodes[1]: {"input": {"required": {}}},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "identity.json"
            path.write_text(json.dumps(workflow), encoding="utf-8")
            with patch.object(
                comfyui_bridge.http, "request",
                return_value=SimpleNamespace(json=lambda: object_info),
            ):
                report = comfyui_bridge.discover_preset_capabilities(
                    "http://127.0.0.1:8188", path, preset="pulid_flux_identity",
                )["pulid_flux_identity"]
        self.assertTrue(report["runnable"])
        self.assertFalse(report["model_weights_verified"])
        self.assertEqual(report["missing_nodes"], [])

    def test_comfyui_reports_missing_custom_nodes_and_stale_models(self):
        workflow = {
            "1": {"class_type": "PulidFluxModelLoader", "inputs": {"model": "removed-model.safetensors"}},
            "2": {"class_type": "ApplyPulidFlux", "inputs": {}},
        }
        object_info = {
            "PulidFluxModelLoader": {"input": {"required": {"model": [["current-model.safetensors"]]}}},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "identity.json"
            path.write_text(json.dumps(workflow), encoding="utf-8")
            with patch.object(
                comfyui_bridge.http, "request",
                return_value=SimpleNamespace(json=lambda: object_info),
            ):
                report = comfyui_bridge.discover_preset_capabilities(
                    "http://127.0.0.1:8188", path, preset="pulid_flux_identity",
                )["pulid_flux_identity"]
        self.assertFalse(report["runnable"])
        self.assertIn("ApplyPulidFlux", report["missing_nodes"])
        self.assertTrue(report["stale_models"])

    def test_remote_comfyui_and_quick_tunnel_keep_explicit_opt_in(self):
        with self.assertRaises(ValueError):
            comfyui_bridge.validate_quick_tunnel_url("https://worker.trycloudflare.com", allow_remote=False)
        self.assertEqual(
            comfyui_bridge.validate_quick_tunnel_url(
                "https://worker.trycloudflare.com", allow_remote=True,
            ),
            "https://worker.trycloudflare.com",
        )
        with self.assertRaises(ValueError):
            comfyui_bridge.validate_quick_tunnel_url("https://example.com", allow_remote=True)

    def test_neural_worker_uses_content_cache_and_reuses_processed_video(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.mp4"
            source.write_bytes(b"video")
            executable = root / "rife-ncnn-vulkan.exe"
            executable.write_bytes(b"tool version one")
            calls = []

            def fake_postprocess(_source, cache_dir, _fps, **_kwargs):
                calls.append(True)
                cache_dir.mkdir(parents=True, exist_ok=True)
                output = cache_dir / "finished.mp4"
                output.write_bytes(b"finished")
                return output, {"applied": True, "warnings": []}

            configuration = {
                "input": str(source), "cache_dir": str(root / "cache"), "fps": 24,
                "upscale": True, "interpolation": "none", "motion_blur": False,
                "codeformer": False, "codeformer_fidelity": 0.65,
            }
            with patch.object(render, "detect_vulkan_tools", return_value={
                "rife": str(executable), "realesrgan": "",
            }), patch.object(render, "vulkan_video_postprocess", side_effect=fake_postprocess), \
                    patch.object(render, "video_is_decodable", return_value=True):
                first = neural_finish_worker.process(configuration)
                second = neural_finish_worker.process(configuration)
                executable.write_bytes(b"tool version two")
                third = neural_finish_worker.process(configuration)
            self.assertTrue(first["applied"])
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertFalse(third["cached"])
            self.assertEqual(calls, [True, True])

    def test_neural_parent_falls_back_to_standard_output_on_worker_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.mp4"
            source.write_bytes(b"original")
            failed = SimpleNamespace(returncode=1, stderr="optional tool unavailable", stdout="")
            with patch.object(render, "probe_duration", return_value=1.0), \
                    patch.object(render.subprocess, "run", return_value=failed):
                output, status = render.neural_finish_video(
                    source, root / "cache", 24, upscale=True,
                )
        self.assertEqual(output, source)
        self.assertFalse(status["applied"])
        self.assertIn("standard FFmpeg", status["warnings"][0])

    def test_neural_finish_status_handles_unconfigured_optional_tools(self):
        with patch.object(render, "detect_vulkan_tools", return_value={"rife": "", "realesrgan": ""}), \
                patch.dict("os.environ", {"CODEFORMER_EXECUTABLE": "", "CODEFORMER_WEIGHTS": ""}):
            status = render.neural_finish_status()
        self.assertFalse(status["rife"]["available"])
        self.assertFalse(status["realesrgan"]["available"])
        self.assertFalse(status["codeformer"]["available"])

    def test_mmaudio_foley_payload_contains_scene_video_and_is_cached(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "scene.mp4"
            video.write_bytes(b"scene clip bytes")
            output = root / "foley.wav"
            calls = []

            def generate(_service, payload, out_path, **_kwargs):
                calls.append(payload)
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_bytes(b"raw")

            def normalize(_source, destination):
                Path(destination).write_bytes(b"normalized")
                return Path(destination)

            with patch.object(audio, "CACHE_DIR", root / "cache"), \
                    patch.object(audio.local_ai, "generate_audio", side_effect=generate), \
                    patch.object(audio.local_ai, "normalize_audio", side_effect=normalize):
                audio.generate_mmaudio("rain and footsteps", 5, output, seed=7, video_path=video)
                audio.generate_mmaudio("rain and footsteps", 5, output, seed=7, video_path=video)
            self.assertEqual(len(calls), 1)
            payload = calls[0]
            self.assertEqual(base64.b64decode(payload["video_base64"]), video.read_bytes())
            self.assertEqual(payload["video_filename"], "scene.mp4")
            self.assertEqual(payload["prompt"], "rain and footsteps")
            self.assertTrue(output.is_file())

    def test_long_mmaudio_foley_is_segmented_and_covers_the_full_scene(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "scene.mp4"
            video.write_bytes(b"full scene")
            output = root / "foley.wav"
            calls = []

            def prepare(_source, destination, offset, duration):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(f"{offset}:{duration}".encode())
                return destination

            def generate(_service, payload, out_path, **_kwargs):
                calls.append(payload)
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_bytes(b"source")

            def normalize(_source, destination):
                seconds = calls[-1]["duration_seconds"]
                with wave.open(str(destination), "wb") as result:
                    result.setnchannels(1)
                    result.setsampwidth(2)
                    result.setframerate(8000)
                    result.writeframes(b"\0\0" * int(seconds * 8000))
                return Path(destination)

            with patch.object(audio, "CACHE_DIR", root / "cache"), \
                    patch.object(audio, "_prepare_mmaudio_video_segment", side_effect=prepare), \
                    patch.object(audio.local_ai, "generate_audio", side_effect=generate), \
                    patch.object(audio.local_ai, "normalize_audio", side_effect=normalize):
                audio.generate_mmaudio("footsteps in rain", 25, output, seed=13, video_path=video)
                with wave.open(str(output), "rb") as result:
                    self.assertAlmostEqual(result.getnframes() / result.getframerate(), 25.0, places=2)
                audio.generate_mmaudio("footsteps in rain", 25, output, seed=13, video_path=video)
            self.assertEqual([item["duration_seconds"] for item in calls], [20.0, 5.0])

    def test_long_mmaudio_generation_requires_a_scene_video(self):
        with self.assertRaisesRegex(ValueError, "scene video is required"):
            audio.generate_mmaudio("wind", 21, Path("unused.wav"))

    def test_large_mmaudio_video_creates_cache_parent_before_compression(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "large.mp4"
            with video.open("wb") as source:
                source.seek(audio.MMAUDIO_MAX_VIDEO_BYTES)
                source.write(b"x")
            output = root / "foley.wav"

            def prepare(_source, destination, _offset, _duration):
                destination.write_bytes(b"compressed")
                return destination

            def generate(_service, _payload, out_path, **_kwargs):
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_bytes(b"source")

            def normalize(_source, destination):
                with wave.open(str(destination), "wb") as result:
                    result.setnchannels(1)
                    result.setsampwidth(2)
                    result.setframerate(8000)
                    result.writeframes(b"\0\0" * 8000)
                return Path(destination)

            cache = root / "cache-does-not-exist"
            with patch.object(audio, "CACHE_DIR", cache), \
                    patch.object(audio, "_prepare_mmaudio_video_segment", side_effect=prepare), \
                    patch.object(audio.local_ai, "generate_audio", side_effect=generate), \
                    patch.object(audio.local_ai, "normalize_audio", side_effect=normalize):
                result = audio.generate_mmaudio("wind", 5, output, video_path=video)
            self.assertTrue(cache.is_dir())
            self.assertTrue(result.is_file())

    def test_scene_foley_generation_records_the_clip_conditioned_stem(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_root = root / "projects"
            clip = root / "scene.mp4"
            clip.write_bytes(b"clip")
            project = jobs.Project({
                "id": "foley-wiring-test", "idea": "A story",
                "settings": {**jobs.DEFAULT_SETTINGS},
                "visualBible": jobs._default_visual_bible("foley-wiring-test"),
                "plan": None, "scene_state": {}, "logs": [],
            })
            scene = planner.Scene(id="foley-scene", title="Footsteps", action="walks across gravel",
                                  duration=25, hero_clip=str(clip))
            project.set_plan(planner.CinematicPlan(scenes=[scene]))
            expected = root / "synced.wav"
            with patch.object(jobs, "STUDIO_ROOT", project_root), \
                    patch.object(jobs, "_render_hero_clip", return_value=None), \
                    patch.object(audio, "generate_mmaudio", return_value=expected) as generate:
                result = jobs.generate_scene_foley(project, scene.id)
            self.assertEqual(result, expected)
            self.assertEqual(generate.call_args.kwargs["video_path"], clip)
            self.assertEqual(generate.call_args.args[1], 25)
            self.assertEqual(project.state(scene.id)["synced_foley_path"], str(expected))
            self.assertIn("walks across gravel", project.state(scene.id)["synced_foley_prompt"])

    def test_cloud_gpu_notebook_is_valid_and_does_not_download_model_weights(self):
        notebook = comfyui_bridge.cloud_gpu_worker_notebook()
        self.assertEqual(notebook["nbformat"], 4)
        code = [
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        for index, source in enumerate(code):
            compile(source, f"notebook-cell-{index}", "exec")
        joined = "\n".join(code + ["".join(cell["source"]) for cell in notebook["cells"]
                                   if cell["cell_type"] == "markdown"])
        self.assertIn("comfyanonymous/ComfyUI.git", joined)
        self.assertIn("cloudflared", joined)
        self.assertIn("no weights were downloaded", joined)
        self.assertNotIn("wget.*checkpoint", joined.lower())

    def test_legacy_project_receives_safe_identity_and_neural_defaults(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            project_dir = root / "legacy-final"
            project_dir.mkdir()
            (project_dir / "project.json").write_text(json.dumps({
                "id": "legacy-final", "idea": "Legacy", "settings": {"style": "Classic"},
                "plan": None, "scene_state": {}, "logs": [], "job": {"status": "idle"},
            }), encoding="utf-8")
            with patch.object(jobs, "STUDIO_ROOT", root):
                project = jobs.load_project("legacy-final")
        self.assertFalse(project.settings["face_identity_qa"])
        self.assertEqual(project.settings["min_face_similarity"], 0.45)
        self.assertEqual(project.settings["max_identity_retries"], 2)
        self.assertFalse(project.settings["neural_motion_blur"])
        self.assertFalse(project.settings["auto_synced_foley"])


if __name__ == "__main__":
    unittest.main()
