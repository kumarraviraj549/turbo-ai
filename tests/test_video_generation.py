import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from tubeforge import cache, comfyui_bridge, jobs, planner, video, video_generation


class VideoGenerationTests(unittest.TestCase):
    def test_request_prompt_is_structured_and_modes_validate_references(self):
        request = video_generation.VideoGenerationRequest(
            prompt="A ranger crosses a flooded street",
            camera_movement="slow tracking move",
            shot_size="Medium shot",
            lighting="blue hour",
            weather="light rain",
            environment_motion="water ripples",
            visual_style="documentary",
        )
        prompt = request.formatted_prompt()
        self.assertIn("Camera: Medium shot, slow tracking move", prompt)
        self.assertIn("Light and atmosphere: blue hour, light rain", prompt)
        self.assertIn("Motion: water ripples", prompt)
        with self.assertRaisesRegex(ValueError, "both reference images"):
            video_generation.VideoGenerationRequest(
                mode=video_generation.GenerationMode.FIRST_LAST_FRAME, prompt="A scene",
            )
        with self.assertRaisesRegex(ValueError, "at least two"):
            video_generation.VideoGenerationRequest(
                mode=video_generation.GenerationMode.MULTI_REFERENCE, prompt="A scene",
            )

    def test_comfy_capabilities_only_advertise_inputs_in_the_workflow(self):
        workflow = {
            "1": {"class_type": "WanVideoTextEncode", "inputs": {
                "positive_prompt": "old prompt", "negative_prompt": "old negative",
            }},
            "2": {"class_type": "LoadImage", "inputs": {"image": "input.png"}},
        }
        capabilities = video_generation.discover_comfy_capabilities(workflow)
        self.assertTrue(capabilities.supports(video_generation.GenerationMode.TEXT_TO_VIDEO))
        self.assertTrue(capabilities.supports(video_generation.GenerationMode.FIRST_FRAME))
        self.assertFalse(capabilities.supports(video_generation.GenerationMode.FIRST_LAST_FRAME))
        self.assertEqual(capabilities.reference_types, {"first_frame"})

    def test_comfy_mask_upload_patches_existing_image_loader_input(self):
        workflow = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "original.png"}},
        }

        patched = comfyui_bridge._patch_media(workflow, "mask.png", "mask")

        self.assertEqual(patched["1"]["inputs"], {"image": "mask.png"})
        self.assertEqual(workflow["1"]["inputs"], {"image": "original.png"})

    def test_comfy_capability_matrix_and_validation_cover_supported_modes(self):
        workflow = {
            "1": {"class_type": "WanVideoTextEncode", "inputs": {
                "positive_prompt": "old prompt", "negative_prompt": "old negative",
            }},
            "2": {"class_type": "LoadImage", "inputs": {"first_frame_image": "first.png"}},
            "3": {"class_type": "LoadImage", "inputs": {"last_frame_image": "last.png"}},
            "4": {"class_type": "ReferenceImage", "inputs": {"character_image": "character.png"}},
            "5": {"class_type": "ReferenceImage", "inputs": {"environment_image": "environment.png"}},
            "6": {"class_type": "LoadVideo", "inputs": {"video": "input.mp4"}},
            "7": {"class_type": "WanVideoExtend", "inputs": {"extend": True}},
            "8": {"class_type": "WanVideoSampler", "inputs": {"seed": 1}},
        }
        capabilities = video_generation.discover_comfy_capabilities(workflow)
        expected = set(video_generation.GenerationMode)
        self.assertEqual(capabilities.modes, expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {}
            for name in ("first.png", "last.png", "character.png", "environment.png", "input.mp4"):
                path = root / name
                path.write_bytes(b"reference")
                files[name] = path
            requests = [
                video_generation.VideoGenerationRequest(prompt="text"),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.IMAGE_TO_VIDEO, prompt="image",
                    references={"first_frame": files["first.png"]},
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.FIRST_FRAME, prompt="first",
                    references={"first_frame": files["first.png"]},
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.FIRST_LAST_FRAME, prompt="keyframes",
                    references={"first_frame": files["first.png"], "last_frame": files["last.png"]},
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.MULTI_REFERENCE, prompt="ingredients",
                    references={"character": [files["character.png"]],
                                "environment": [files["environment.png"]]},
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.VIDEO_TO_VIDEO, prompt="transform",
                    source_video=files["input.mp4"],
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.VARIATIONS, prompt="variants", variations=2,
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.CONTINUATION, prompt="continue",
                    source_video=files["input.mp4"],
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.REGENERATION, prompt="regenerate",
                ),
                video_generation.VideoGenerationRequest(
                    mode=video_generation.GenerationMode.STORYBOARD_SCENE, prompt="storyboard",
                ),
            ]
            for request in requests:
                with self.subTest(mode=request.mode):
                    video_generation.validate_request_for_provider(request, capabilities)

    def test_openrouter_capabilities_include_only_model_declared_frame_types(self):
        model = {
            "id": "test/model",
            "supported_frame_images": ["first_frame", "last_frame"],
            "seed": True,
        }
        capabilities = video_generation.discover_openrouter_capabilities(model)
        self.assertTrue(capabilities.paid)
        self.assertTrue(capabilities.supports(video_generation.GenerationMode.FIRST_LAST_FRAME))
        self.assertTrue(capabilities.supports(video_generation.GenerationMode.VARIATIONS))
        self.assertEqual(capabilities.reference_types, {"first_frame", "last_frame"})

    def test_openrouter_zero_price_is_free_only_when_catalog_explicitly_marks_it(self):
        free_model = {
            "id": "test/model:free",
            "pricing_skus": {"text_to_video_720p": 0, "text_to_video_audio_720p": "0.0"},
        }
        self.assertFalse(video_generation.discover_openrouter_capabilities(free_model).paid)
        unknown_model = {
            "id": "test/model",
            "pricing_skus": {"text_to_video_720p": 0},
        }
        self.assertTrue(video_generation.discover_openrouter_capabilities(unknown_model).paid)

    def test_openrouter_adapter_turns_negative_prompt_into_supported_prompt_instruction(self):
        capabilities = video_generation.ProviderCapabilities(
            "openrouter", "Hosted", {video_generation.GenerationMode.TEXT_TO_VIDEO},
        )
        request = video_generation.VideoGenerationRequest(
            prompt="A traveler crosses a valley", negative_prompt="text, logos",
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(video, "generate_ai_clip", return_value={"usd": 0.0}) as generate:
                video_generation.VideoGenerationManager().generate(
                    capabilities, {"model": {"id": "test/model"}},
                    request, Path(directory) / "candidate.mp4",
                )
        self.assertIn("Avoid depicting: text, logos", generate.call_args.args[0])

    def test_metadata_distinguishes_unreported_actual_cost_from_settled_estimate(self):
        capability = video_generation.ProviderCapabilities(
            "comfyui_remote", "Remote ComfyUI", set(), paid=True,
        )
        request = video_generation.VideoGenerationRequest(prompt="A cinematic scene")
        metadata = video_generation.generation_metadata(
            request, capability, {"settled_cost_usd": 0.4},
            timestamp="2025-01-01T00:00:00Z", cost_estimate_usd=0.4,
        )
        self.assertIsNone(metadata["actual_cost_usd"])
        self.assertEqual(metadata["settled_cost_usd"], 0.4)

    def test_openrouter_sends_both_frame_images_only_when_model_supports_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, last = root / "first.png", root / "last.png"
            Image.new("RGB", (4, 4), "red").save(first)
            Image.new("RGB", (4, 4), "blue").save(last)
            responses = [
                type("Response", (), {"json": lambda self: {
                    "id": "video-job", "status": "completed", "unsigned_urls": ["https://example.test/clip.mp4"],
                }})(),
                type("Response", (), {"content": b"v" * 10001})(),
            ]
            with patch.object(video.config, "openrouter_key", return_value="test-key"), \
                    patch.object(video, "breaker_reason", return_value=""), \
                    patch.object(video, "model_info", return_value={
                        "id": "test/model", "supported_durations": [5], "supported_resolutions": ["720p"],
                        "supported_aspect_ratios": ["16:9"],
                        "supported_frame_images": ["first_frame", "last_frame"], "seed": True,
                    }), \
                    patch.object(video.cache, "get_bytes", return_value=None), \
                    patch.object(video.cache, "put_bytes"), \
                    patch.object(video.cache, "record_usage"), \
                    patch.object(video, "request", side_effect=responses) as provider_request:
                video.generate_ai_clip(
                    "A cinematic shot", root / "result.mp4", "test/model", 5, "720p", "16:9",
                    first_frame=first, last_frame=last,
                )
            body = provider_request.call_args_list[0].kwargs["json"]
            self.assertEqual(
                [frame["frame_type"] for frame in body["frame_images"]],
                ["first_frame", "last_frame"],
            )

    def test_comfy_negative_prompt_and_seed_are_patched_without_mutating_source(self):
        workflow = {
            "1": {"class_type": "WanVideoTextEncode", "inputs": {
                "positive_prompt": "old positive", "negative_prompt": "old negative",
            }},
            "2": {"class_type": "WanVideoSampler", "inputs": {"seed": 12}},
        }
        request = video_generation.VideoGenerationRequest(
            prompt="new positive", negative_prompt="new negative", seed=99,
        )
        updated = video_generation._replace_workflow_prompts(workflow, request)
        self.assertEqual(updated["1"]["inputs"]["negative_prompt"], "new negative")
        self.assertEqual(updated["2"]["inputs"]["seed"], 99)
        self.assertEqual(workflow["1"]["inputs"]["positive_prompt"], "old positive")
        self.assertEqual(workflow["2"]["inputs"]["seed"], 12)

    def test_provider_routing_blocks_paid_services_without_opt_in_approval_and_budget(self):
        request = video_generation.VideoGenerationRequest(prompt="A coastal storm")
        local = video_generation.ProviderCapabilities(
            "comfyui_local", "ComfyUI local", {video_generation.GenerationMode.TEXT_TO_VIDEO},
        )
        hosted = video_generation.ProviderCapabilities(
            "openrouter", "Hosted", {video_generation.GenerationMode.TEXT_TO_VIDEO}, paid=True,
        )
        self.assertEqual(
            video_generation.choose_provider("automatic", request, [local, hosted]).provider_id,
            "comfyui_local",
        )
        with self.assertRaises(PermissionError):
            video_generation.choose_provider(
                "free", request, [hosted], paid_allowed=True, premium_approved=True,
                paid_estimate_usd=1.0, budget_allows=True,
            )
        with self.assertRaises(PermissionError):
            video_generation.choose_provider(
                "premium", request, [hosted], paid_allowed=True, premium_approved=False,
                paid_estimate_usd=1.0, budget_allows=True,
            )
        with self.assertRaises(PermissionError):
            video_generation.choose_provider(
                "premium", request, [hosted], paid_allowed=True, premium_approved=True,
                paid_estimate_usd=1.0, budget_allows=False,
            )
        choice = video_generation.choose_provider(
            "premium", request, [hosted], paid_allowed=True, premium_approved=True,
            paid_estimate_usd=0.25, budget_allows=True,
        )
        self.assertEqual((choice.provider_id, choice.estimate_usd), ("openrouter", 0.25))

    def test_free_router_skips_workflows_missing_requested_reference_types(self):
        with tempfile.TemporaryDirectory() as directory:
            character = Path(directory) / "character.png"
            environment = Path(directory) / "environment.png"
            character.write_bytes(b"character")
            environment.write_bytes(b"environment")
            request = video_generation.VideoGenerationRequest(
                mode=video_generation.GenerationMode.MULTI_REFERENCE,
                prompt="A scene with consistent visual references",
                references={"character": [character], "environment": [environment]},
            )
            incomplete = video_generation.ProviderCapabilities(
                "local_incomplete", "Local workflow without location input",
                {video_generation.GenerationMode.MULTI_REFERENCE},
                {"character"},
            )
            complete = video_generation.ProviderCapabilities(
                "local_complete", "Local workflow with all requested inputs",
                {video_generation.GenerationMode.MULTI_REFERENCE},
                {"character", "environment"},
            )
            choice = video_generation.choose_provider("free", request, [incomplete, complete])
            self.assertEqual(choice.provider_id, "local_complete")
            with self.assertRaisesRegex(ValueError, "all requested reference types"):
                video_generation.choose_provider("free", request, [incomplete])

    def test_generation_metadata_keeps_all_references_of_each_role(self):
        capability = video_generation.ProviderCapabilities(
            "comfyui_local", "ComfyUI", set(), reference_types={"character"},
        )
        with tempfile.TemporaryDirectory() as directory:
            character_refs = [Path(directory) / "one.png", Path(directory) / "two.png"]
            request = video_generation.VideoGenerationRequest(
                prompt="A scene", references={"character": character_refs},
            )
            metadata = video_generation.generation_metadata(
                request, capability, {}, timestamp="2025-01-01T00:00:00Z",
            )
        self.assertEqual(metadata["references"]["character"], [str(path) for path in character_refs])

    def test_daily_video_budget_reserves_atomically_and_settles_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(cache, "OUTPUT_ROOT", root), \
                    patch.object(cache, "USAGE_FILE", root / "usage.json"), \
                    patch.object(cache, "USAGE_BACKUP_FILE", root / "usage.json.bak"):
                self.assertTrue(cache.reserve_video_budget(0.7, 1.0))
                self.assertFalse(cache.reserve_video_budget(0.4, 1.0))
                cache.settle_video_budget(0.7, 0.5)
                self.assertEqual(cache.usage_today()["video_usd"], 0.5)
                self.assertEqual(cache.usage_today()["video_usd_reserved"], 0.0)

    def test_daily_video_budget_is_global_and_survives_utc_day_rollover(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(cache, "OUTPUT_ROOT", root), \
                    patch.object(cache, "USAGE_FILE", root / "usage.json"), \
                    patch.object(cache, "USAGE_BACKUP_FILE", root / "usage.json.bak"):
                cache.set_video_daily_budget(0.0)
                self.assertFalse(cache.reserve_video_budget(0.2))
                cache.set_video_daily_budget(0.75)
                self.assertTrue(cache.reserve_video_budget(0.5))
                with patch.object(cache, "_today", return_value="2099-01-01"):
                    usage = cache.usage_today()
                self.assertEqual(usage["daily_video_budget_usd"], 0.75)
                self.assertEqual(usage["video_usd_reserved"], 0.0)

    def test_generation_versions_are_cached_and_only_approval_changes_timeline(self):
        scene = planner.Scene(id="scene", title="A canyon", video_prompt="A river cuts through a canyon")
        cap = video_generation.ProviderCapabilities(
            "comfyui_local", "Local ComfyUI", {video_generation.GenerationMode.TEXT_TO_VIDEO},
            model_id="Wan workflow",
        )
        request = video_generation.VideoGenerationRequest(prompt="A river cuts through a canyon")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(jobs, "STUDIO_ROOT", root / "projects"), \
                    patch.object(video_generation.VideoGenerationManager, "discover",
                                 return_value=[(cap, {"workflow": {}})]), \
                    patch.object(video_generation.VideoGenerationManager, "generate",
                                 side_effect=lambda _cap, _cfg, _req, out, **_kwargs:
                                 (out.parent.mkdir(parents=True, exist_ok=True),
                                  out.write_bytes(b"video"),
                                  {"path": str(out), "usd": 0.0, "cached": False})[-1]) as generate:
                project = jobs.Project({
                    "id": "versioned", "settings": dict(jobs.DEFAULT_SETTINGS),
                    "plan": planner.CinematicPlan(scenes=[scene]).model_dump(by_alias=True),
                    "scene_state": {}, "logs": [], "job": {"status": "idle"},
                })
                candidates = jobs.generate_video_candidates(project, scene.id, request, routing_mode="free")
                cached = jobs.generate_video_candidates(project, scene.id, request, routing_mode="free")
                self.assertEqual(candidates[0]["id"], cached[0]["id"])
                self.assertEqual(generate.call_count, 1)
                persisted = json.loads((project.dir / "project.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    persisted["scene_state"][scene.id]["video_versions"][0]["id"],
                    candidates[0]["id"],
                )
                self.assertFalse(project.plan.scenes[0].hero_clip)
                approved = jobs.approve_video_version(project, scene.id, candidates[0]["id"])
                self.assertEqual(approved, Path(candidates[0]["path"]))
                self.assertEqual(project.plan.scenes[0].hero_clip, str(approved))
                with patch.object(jobs, "render_size", return_value=(64, 64, (64, 64))):
                    self.assertEqual(
                        jobs.ensure_visual(project, project.plan.scenes[0], lambda _message: None,
                                           lambda: False),
                        ("video", approved),
                    )
                jobs.reject_video_version(project, scene.id, candidates[0]["id"])
                self.assertFalse(project.plan.scenes[0].hero_clip)
                self.assertTrue(approved.is_file())

    def test_paid_cached_provider_result_settles_zero_reported_usage(self):
        scene = planner.Scene(id="scene", title="A canyon")
        capability = video_generation.ProviderCapabilities(
            "openrouter", "Hosted video", {video_generation.GenerationMode.TEXT_TO_VIDEO},
            model_id="test/model",
            paid=True,
        )
        request = video_generation.VideoGenerationRequest(prompt="A river cuts through a canyon")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = dict(jobs.DEFAULT_SETTINGS)
            settings.update({
                "allow_paid_video": True,
                "paid_video_budget_usd": 1.0,
                "paid_video_spent_usd": 0.0,
            })
            with patch.object(jobs, "STUDIO_ROOT", root / "projects"), \
                    patch.object(video_generation.VideoGenerationManager, "discover",
                                 return_value=[(capability, {"model": {"id": "test/model"}})]), \
                    patch.object(video_generation.VideoGenerationManager, "generate",
                                 return_value={"usd": 0.0, "cached": True}), \
                    patch.object(jobs.video, "estimate_cost", return_value=0.5), \
                    patch.object(jobs.video, "can_spend_paid_video", side_effect=[True, True]), \
                    patch.object(jobs.cache, "usage_today", return_value={
                        "video_usd": 0.0, "video_usd_reserved": 0.0,
                    }), \
                    patch.object(jobs.cache, "video_daily_budget", return_value=1.0), \
                    patch.object(jobs.cache, "reserve_video_budget", return_value=True), \
                    patch.object(jobs.cache, "settle_video_budget") as settle:
                project = jobs.Project({
                    "id": "cached-paid", "settings": settings,
                    "plan": planner.CinematicPlan(scenes=[scene]).model_dump(by_alias=True),
                    "scene_state": {}, "logs": [], "job": {"status": "idle"},
                })
                candidates = jobs.generate_video_candidates(
                    project, scene.id, request, routing_mode="premium",
                    provider_id="openrouter", premium_approved=True,
                )
        settle.assert_called_once_with(0.5, 0.0)
        self.assertEqual(project.settings["paid_video_spent_usd"], 0.0)
        self.assertEqual(candidates[0]["actual_cost_usd"], 0.0)
        self.assertEqual(candidates[0]["estimated_cost_usd"], 0.5)

    def test_generation_failure_and_cancellation_preserve_existing_clip(self):
        scene = planner.Scene(id="scene", title="A scene", hero_clip="old.mp4")
        cap = video_generation.ProviderCapabilities(
            "comfyui_local", "Local ComfyUI", {video_generation.GenerationMode.TEXT_TO_VIDEO},
        )
        request = video_generation.VideoGenerationRequest(prompt="A new scene")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_clip = root / "old.mp4"
            old_clip.write_bytes(b"approved")
            scene.hero_clip = str(old_clip)
            project = jobs.Project({
                "id": "safe-failure", "settings": dict(jobs.DEFAULT_SETTINGS),
                "plan": planner.CinematicPlan(scenes=[scene]).model_dump(by_alias=True),
                "scene_state": {}, "logs": [], "job": {"status": "idle"},
            })
            with patch.object(jobs, "STUDIO_ROOT", root / "projects"), \
                    patch.object(video_generation.VideoGenerationManager, "discover",
                                 return_value=[(cap, {})]), \
                    patch.object(video_generation.VideoGenerationManager, "generate",
                                 side_effect=RuntimeError("provider failed")):
                with self.assertRaisesRegex(RuntimeError, "provider failed"):
                    jobs.generate_video_candidates(project, scene.id, request)
                self.assertEqual(Path(project.plan.scenes[0].hero_clip).read_bytes(), b"approved")
                with self.assertRaises(jobs.Cancelled):
                    jobs.generate_video_candidates(
                        project, scene.id, request, should_cancel=lambda: True,
                    )
                self.assertEqual(Path(project.plan.scenes[0].hero_clip).read_bytes(), b"approved")

    def test_flow_pack_contains_story_and_continuity_context_without_automation(self):
        scene = planner.Scene(id="one", title="Arrival", video_prompt="A traveler arrives")
        plan = planner.CinematicPlan(title="Journey", storyline="A traveler crosses the valley", scenes=[scene])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "first.png"
            last = root / "last.png"
            image.write_bytes(b"frame")
            last.write_bytes(b"last frame")
            pack_path = video.export_flow_pack(
                scene, image, root / "flow.json", plan=plan, scene_index=1,
                aspect_ratio="9:16 portrait", last_frame=last,
                references={
                    "characters": ["character.png"], "environments": ["location.png"],
                    "objects": ["prop.png"], "styles": ["style.png"],
                    "compositions": ["composition.png"],
                },
            )
            pack = json.loads(pack_path.read_text(encoding="utf-8"))
        self.assertFalse(pack["automation"])
        self.assertEqual(pack["story_synopsis"], "A traveler crosses the valley")
        self.assertEqual(pack["scene_order"][0]["title"], "Arrival")
        self.assertEqual(pack["aspect_ratio"], "9:16")
        self.assertEqual(pack["last_frame_guidance"], str(last))
        self.assertEqual(pack["environment_references"], ["location.png"])
        self.assertEqual(pack["composition_references"], ["composition.png"])
        self.assertIn("continuity", pack["continuity_instructions"])

    def test_imported_video_is_normalized_and_original_is_retained(self):
        scene = planner.Scene(id="hero", title="Hero", is_hero_scene=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = jobs.Project({
                "id": "import-normalization", "settings": dict(jobs.DEFAULT_SETTINGS),
                "plan": planner.CinematicPlan(scenes=[scene]).model_dump(by_alias=True),
                "scene_state": {}, "hero_beats": [{
                    "scene_id": scene.id, "scene_index": 0, "is_hero_scene": True,
                }],
                "logs": [], "job": {"status": "idle"},
            })
            with patch.object(jobs, "STUDIO_ROOT", root / "projects"):
                def fake_run(command, **_kwargs):
                    if command[0] == "ffmpeg":
                        Path(command[-1]).write_bytes(b"normalized")
                        return subprocess.CompletedProcess(command, 0, "", "")
                    return subprocess.CompletedProcess(command, 0, "video\n", "")

                with patch.object(jobs.subprocess, "run", side_effect=fake_run):
                    normalized = jobs.attach_hero_clip(project, 0, b"source", "external.mov")
                metadata = project.state(scene.id)["video_versions"][0]
                self.assertTrue(normalized.is_file())
                self.assertTrue(Path(metadata["original_path"]).is_file())
                self.assertEqual(Path(metadata["original_path"]).read_bytes(), b"source")
                self.assertEqual(metadata["provider"], "manual_import")
                self.assertEqual(metadata["status"], "approved")


if __name__ == "__main__":
    unittest.main()
