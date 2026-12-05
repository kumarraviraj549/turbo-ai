"""Provider-neutral request validation, capability discovery, routing and prompt shaping."""
from __future__ import annotations

import math
import ipaddress
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Optional, Set
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class GenerationMode(str, Enum):
    TEXT_TO_VIDEO = "text_to_video"
    IMAGE_TO_VIDEO = "image_to_video"
    FIRST_FRAME = "first_frame"
    FIRST_LAST_FRAME = "first_last_frame"
    MULTI_REFERENCE = "multi_reference"
    VIDEO_TO_VIDEO = "video_to_video"
    VARIATIONS = "variations"
    CONTINUATION = "continuation"
    REGENERATION = "regeneration"
    STORYBOARD_SCENE = "storyboard_scene"


class ReferenceImages(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_frame: Optional[Path] = None
    last_frame: Optional[Path] = None
    character: list[Path] = Field(default_factory=list)
    environment: list[Path] = Field(default_factory=list)
    object: list[Path] = Field(default_factory=list)
    style: list[Path] = Field(default_factory=list)
    composition: list[Path] = Field(default_factory=list)
    source_video: Optional[Path] = None

    def paths(self) -> Iterable[Path]:
        for value in self.model_dump().values():
            if isinstance(value, Path):
                yield value
            elif isinstance(value, list):
                yield from (path for path in value if isinstance(path, Path))

    def image_paths(self) -> list[tuple[str, Path]]:
        return [
            (name, path)
            for name in ("first_frame", "last_frame", "character", "environment",
                         "object", "style", "composition")
            for path in ([getattr(self, name)] if isinstance(getattr(self, name), Path)
                         else (getattr(self, name) or []))
            if isinstance(path, Path)
        ]


class VideoGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: GenerationMode = GenerationMode.TEXT_TO_VIDEO
    prompt: str = Field(min_length=1, max_length=12000)
    negative_prompt: str = Field(default="", max_length=4000)
    duration: float = Field(default=5.0, ge=1.0, le=60.0)
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    fps: int = Field(default=24, ge=1, le=120)
    camera_movement: str = ""
    shot_size: str = ""
    camera_angle: str = ""
    camera_position: str = ""
    lens: str = ""
    depth_of_field: str = ""
    lighting: str = ""
    weather: str = ""
    time_of_day: str = ""
    subject_action: str = ""
    environment_motion: str = ""
    background_activity: str = ""
    movement_direction: str = ""
    opening_frame: str = ""
    ending_frame: str = ""
    motion_intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    visual_style: str = ""
    colour_palette: str = ""
    seed: Optional[int] = None
    references: ReferenceImages = Field(default_factory=ReferenceImages)
    variations: int = Field(default=1, ge=1, le=8)
    source_video: Optional[Path] = None

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, value: str) -> str:
        if not re.fullmatch(r"\d{1,2}:\d{1,2}", value.strip()):
            raise ValueError("Aspect ratio must use the W:H form, such as 16:9 or 9:16.")
        return value.strip()

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, value: str) -> str:
        if value not in {"360p", "480p", "720p", "768p", "1080p", "2K", "4K"}:
            raise ValueError("Choose a supported video resolution.")
        return value

    @model_validator(mode="after")
    def validate_references(self):
        if self.mode in (GenerationMode.IMAGE_TO_VIDEO, GenerationMode.FIRST_FRAME) \
                and not self.references.first_frame:
            raise ValueError(f"{self.mode.value.replace('_', ' ')} mode requires a first-frame image.")
        if self.mode == GenerationMode.FIRST_LAST_FRAME:
            if not self.references.first_frame or not self.references.last_frame:
                raise ValueError("First-frame/last-frame mode requires both reference images.")
        if self.mode == GenerationMode.MULTI_REFERENCE and len(self.references.image_paths()) < 2:
            raise ValueError("Multi-reference mode requires at least two reference images.")
        if self.mode == GenerationMode.VIDEO_TO_VIDEO and not (
            self.source_video or self.references.source_video
        ):
            raise ValueError("Video-to-video mode requires a source video.")
        if self.mode == GenerationMode.CONTINUATION and not (
            self.source_video or self.references.source_video
        ):
            raise ValueError("Continuation mode requires a source video.")
        if self.mode == GenerationMode.VARIATIONS and self.variations < 2:
            raise ValueError("Variation mode requires at least two candidates.")
        return self

    def validate_reference_files(self) -> None:
        for path in self.references.paths():
            if not path.is_file():
                raise ValueError(f"Reference media is missing: {path}")
        source = self.source_video or self.references.source_video
        if source and not source.is_file():
            raise ValueError(f"Source video is missing: {source}")

    def formatted_prompt(self) -> str:
        sections = [self.prompt.strip()]
        camera = ", ".join(value for value in (
            self.shot_size, self.camera_angle, self.camera_position,
            self.camera_movement, self.lens,
        ) if value)
        if camera:
            sections.append(f"Camera: {camera}.")
        atmosphere = ", ".join(value for value in (self.lighting, self.time_of_day, self.weather) if value)
        if atmosphere:
            sections.append(f"Light and atmosphere: {atmosphere}.")
        motion = ", ".join(value for value in (
            self.subject_action, self.environment_motion,
            f"motion intensity {self.motion_intensity:.1f}/1.0",
        ) if value)
        if motion:
            sections.append(f"Motion: {motion}.")
        background = ", ".join(value for value in (
            self.background_activity, self.movement_direction,
        ) if value)
        if background:
            sections.append(f"Background and screen direction: {background}.")
        focus = ", ".join(value for value in (
            self.depth_of_field,
            f"opening frame: {self.opening_frame}" if self.opening_frame else "",
            f"ending frame: {self.ending_frame}" if self.ending_frame else "",
        ) if value)
        if focus:
            sections.append(f"Shot design: {focus}.")
        finish = ", ".join(value for value in (self.visual_style, self.colour_palette) if value)
        if finish:
            sections.append(f"Visual treatment: {finish}.")
        sections.append(f"Continuous cinematic video, {self.duration:g} seconds, {self.aspect_ratio}, "
                        f"{self.resolution}, {self.fps} fps.")
        return "\n".join(sections)


@dataclass(frozen=True)
class ProviderCapabilities:
    provider_id: str
    display_name: str
    modes: Set[GenerationMode]
    reference_types: Set[str] = field(default_factory=set)
    model_id: str = ""
    paid: bool = False
    available: bool = True
    detail: str = ""

    def supports(self, mode: GenerationMode) -> bool:
        return mode in self.modes


@dataclass(frozen=True)
class ProviderChoice:
    provider_id: str
    estimate_usd: Optional[float] = None


_TEXT_MODE_SET = {
    GenerationMode.TEXT_TO_VIDEO, GenerationMode.REGENERATION,
    GenerationMode.VARIATIONS, GenerationMode.STORYBOARD_SCENE,
}


def discover_comfy_capabilities(workflow: dict, provider_id: str = "comfyui_local") -> ProviderCapabilities:
    """Infer only capabilities exposed by the imported API workflow's actual node inputs."""
    prompt_nodes = []
    image_bindings = []
    video_inputs = []
    extend_nodes = []
    has_seed = False
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        class_type = str(node.get("class_type", "")).casefold()
        inputs = node["inputs"]
        for key, value in inputs.items():
            key_lower = str(key).casefold()
            if isinstance(value, str) and ("text" in key_lower or "prompt" in key_lower) \
                    and "negative" not in key_lower:
                prompt_nodes.append((str(node_id), class_type, key_lower))
            if "seed" in key_lower and isinstance(value, (int, float)):
                has_seed = True
            if isinstance(value, (str, type(None))) and (
                "loadimage" in class_type or "image" in key_lower or "frame" in key_lower
            ):
                image_bindings.append((str(node_id), class_type, key_lower))
            video_path_input = key_lower in (
                "video", "video_path", "videopath", "input_video", "source_video", "video_file",
            )
            video_loader_path = (
                "loadvideo" in class_type and key_lower in ("video", "path", "filename", "file")
            )
            if isinstance(value, str) and (video_path_input or video_loader_path):
                video_inputs.append((str(node_id), class_type, key_lower))
            if any(token in (class_type + " " + key_lower) for token in ("continue", "extend")):
                extend_nodes.append((str(node_id), key_lower))

    modes = set()
    if prompt_nodes:
        modes.update(_TEXT_MODE_SET)
    first_image = any(any(token in key for token in ("first", "start", "init")) for _, _, key in image_bindings)
    last_image = any(any(token in key for token in ("last", "end", "final")) for _, _, key in image_bindings)
    if prompt_nodes and image_bindings:
        modes.update({GenerationMode.IMAGE_TO_VIDEO, GenerationMode.FIRST_FRAME})
    if prompt_nodes and first_image and last_image:
        modes.add(GenerationMode.FIRST_LAST_FRAME)
    if prompt_nodes and video_inputs:
        modes.add(GenerationMode.VIDEO_TO_VIDEO)
    if prompt_nodes and extend_nodes and video_inputs:
        modes.add(GenerationMode.CONTINUATION)
    if prompt_nodes and has_seed:
        modes.add(GenerationMode.VARIATIONS)
    reference_types = {"first_frame"} if image_bindings else set()
    role_keys = {role for _, _, key in image_bindings for role, tokens in {
        "character": ("character", "subject", "person"),
        "environment": ("environment", "location", "scene"),
        "object": ("object", "prop", "item"),
        "style": ("style", "reference"),
        "composition": ("composition", "layout", "pose"),
    }.items() if any(token in key for token in tokens)}
    reference_types.update(role_keys)
    if last_image:
        reference_types.add("last_frame")
    if prompt_nodes and len(role_keys) >= 2:
        modes.add(GenerationMode.MULTI_REFERENCE)
    if video_inputs:
        reference_types.add("source_video")
    detail = "Capabilities inferred from workflow inputs only; model weights and custom-node availability are not verified."
    return ProviderCapabilities(
        provider_id, "ComfyUI", modes, reference_types, paid=provider_id == "comfyui_remote",
        available=True, detail=detail,
    )


def discover_openrouter_capabilities(model: dict) -> ProviderCapabilities:
    frame_types = set(model.get("supported_frame_images") or [])
    modes = set(_TEXT_MODE_SET)
    refs = set()
    if "first_frame" in frame_types:
        modes.update({GenerationMode.IMAGE_TO_VIDEO, GenerationMode.FIRST_FRAME})
        refs.add("first_frame")
    if "first_frame" in frame_types and "last_frame" in frame_types:
        modes.add(GenerationMode.FIRST_LAST_FRAME)
        refs.add("last_frame")
    if model.get("seed"):
        modes.add(GenerationMode.VARIATIONS)
    model_id = str(model.get("id") or "")
    prices = []
    for value in (model.get("pricing_skus") or {}).values():
        try:
            prices.append(float(value))
        except (TypeError, ValueError):
            continue
    explicitly_free = model.get("is_free_tier") is True or model_id.lower().endswith(":free")
    zero_priced = bool(prices) and all(math.isfinite(value) and value == 0.0 for value in prices)
    is_free = explicitly_free and zero_priced
    detail = (
        "Current catalog marks this model as zero-priced; rate limits and availability can change."
        if is_free else ""
    )
    return ProviderCapabilities(
        "openrouter", "OpenRouter hosted video", modes, refs,
        model_id=model_id, paid=not is_free, detail=detail,
    )


def validate_request_for_provider(
    request: VideoGenerationRequest, capabilities: ProviderCapabilities,
) -> None:
    request.validate_reference_files()
    if not capabilities.available:
        raise ValueError(f"{capabilities.display_name} is unavailable: {capabilities.detail}")
    if not capabilities.supports(request.mode):
        raise ValueError(
            f"{capabilities.display_name} does not expose {request.mode.value.replace('_', ' ')} "
            "inputs in the selected model/workflow. Choose another workflow or mode."
        )
    requested_refs = {name for name, _ in request.references.image_paths()}
    if request.source_video or request.references.source_video:
        requested_refs.add("source_video")
    unsupported = requested_refs - capabilities.reference_types
    if unsupported:
        raise ValueError(
            f"{capabilities.display_name} does not support these requested reference types: "
            f"{', '.join(sorted(unsupported))}."
        )


def choose_provider(
    mode: str,
    request: VideoGenerationRequest,
    providers: Iterable[ProviderCapabilities],
    *,
    paid_allowed: bool = False,
    premium_approved: bool = False,
    paid_estimate_usd: Optional[float] = None,
    budget_allows: bool = False,
) -> ProviderChoice:
    """Free/automatic never selects a paid adapter; premium requires opt-in, approval and budget."""
    if mode not in {"free", "automatic", "premium"}:
        raise ValueError("Routing mode must be free, automatic, or premium.")
    mode_available = [
        provider for provider in providers
        if provider.available and provider.supports(request.mode)
    ]
    available = []
    for provider in mode_available:
        try:
            validate_request_for_provider(request, provider)
        except ValueError:
            continue
        available.append(provider)
    free = [provider for provider in available if not provider.paid]
    if mode == "premium":
        if not paid_allowed:
            raise PermissionError("Paid video is disabled in project settings.")
        if not premium_approved:
            raise PermissionError("Explicit approval is required before a paid video request.")
        paid = [provider for provider in available if provider.paid]
        if not paid:
            raise ValueError("No compatible paid video provider is available for this request.")
        if paid_estimate_usd is None or not math.isfinite(float(paid_estimate_usd)) or paid_estimate_usd <= 0:
            raise ValueError("A known positive cost estimate is required before paid generation.")
        if not budget_allows:
            raise PermissionError("The estimated cost exceeds the remaining project or daily video budget.")
        return ProviderChoice(paid[0].provider_id, float(paid_estimate_usd))
    if free:
        return ProviderChoice(free[0].provider_id)
    if not mode_available:
        raise ValueError(
        "No configured provider supports this generation mode. Configure a compatible local ComfyUI "
        "workflow or currently zero-priced hosted video model, or use the manual Flow prompt pack / import a clip."
        )
    if not available:
        raise ValueError(
            "No configured provider supports this generation mode and all requested reference types. "
            "Choose a compatible workflow or remove unsupported references."
        )
    raise PermissionError(
        "Free and automatic routing do not call paid video services. Use a compatible local workflow "
        "or explicitly choose Premium and approve its estimate."
    )


def generation_metadata(
    request: VideoGenerationRequest, provider: ProviderCapabilities, result: dict, *,
    timestamp: str, cost_estimate_usd: Optional[float] = None,
) -> dict:
    actual_cost = result.get("usd")
    if actual_cost is not None:
        actual_cost = float(actual_cost)
        if not math.isfinite(actual_cost) or actual_cost < 0:
            actual_cost = None
    reference_paths = {}
    for name, path in request.references.image_paths():
        reference_paths.setdefault(name, []).append(str(path))
    return {
        "provider": provider.provider_id,
        "model": provider.model_id or result.get("model", ""),
        "mode": request.mode.value,
        "prompt": request.formatted_prompt(),
        "negative_prompt": request.negative_prompt,
        "references": {
            **reference_paths,
            **({"source_video": str(request.source_video or request.references.source_video)}
               if request.source_video or request.references.source_video else {}),
        },
        "seed": request.seed,
        "parameters": {
            "duration": request.duration, "resolution": request.resolution,
            "aspect_ratio": request.aspect_ratio, "fps": request.fps,
            "camera_movement": request.camera_movement, "shot_size": request.shot_size,
            "camera_angle": request.camera_angle, "camera_position": request.camera_position,
            "lens": request.lens, "depth_of_field": request.depth_of_field, "lighting": request.lighting,
            "weather": request.weather, "time_of_day": request.time_of_day,
            "subject_action": request.subject_action, "environment_motion": request.environment_motion,
            "background_activity": request.background_activity,
            "movement_direction": request.movement_direction,
            "opening_frame": request.opening_frame, "ending_frame": request.ending_frame,
            "motion_intensity": request.motion_intensity, "visual_style": request.visual_style,
            "colour_palette": request.colour_palette,
        },
        "estimated_cost_usd": cost_estimate_usd,
        "actual_cost_usd": actual_cost,
        "settled_cost_usd": (
            float(result.get("settled_cost_usd", result.get("usd", 0.0)) or 0.0)
        ),
        "created_at": timestamp,
        "status": "candidate",
        "approved": False,
        "path": str(result.get("path", "")),
        "source_path": str(result.get("source_path", "")),
        "cached": bool(result.get("cached", False)),
    }


class VideoGenerationManager:
    """Thin orchestration layer over TubeForge's existing, documented provider adapters."""

    def discover(self, settings: dict, *, allow_network: bool = True) -> list[tuple[ProviderCapabilities, dict]]:
        from . import comfyui_bridge, config, video

        found = []
        endpoint = str(settings.get("comfyui_url") or "").strip()
        workflow_path = Path(str(settings.get("comfyui_workflow_json") or ""))
        if endpoint and workflow_path.is_file():
            try:
                parsed = urlparse(endpoint)
                try:
                    loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
                except ValueError:
                    loopback = (parsed.hostname or "").lower() == "localhost"
                remote = not loopback
                endpoint = comfyui_bridge.validate_endpoint(
                    endpoint, allow_remote=bool(settings.get("allow_remote_comfy", False))
                )
                workflow = video.import_comfy_workflow(workflow_path)
                provider_id = "comfyui_remote" if remote else "comfyui_local"
                preset = str(settings.get("comfyui_video_preset", "wan22_video"))
                preset_info = comfyui_bridge.PRESETS.get(preset, {})
                if preset_info.get("kind") != "video":
                    raise ValueError("Select a ComfyUI video workflow profile.")
                capability = discover_comfy_capabilities(workflow, provider_id)
                if remote:
                    capability = ProviderCapabilities(
                        capability.provider_id, capability.display_name,
                        capability.modes - {GenerationMode.VIDEO_TO_VIDEO, GenerationMode.CONTINUATION},
                        capability.reference_types - {"source_video"},
                        model_id=str(preset_info.get("model_family", "")),
                        paid=True, available=capability.available,
                        detail=capability.detail + " Source-video paths are not passed to remote instances.",
                    )
                else:
                    capability = ProviderCapabilities(
                        capability.provider_id, capability.display_name, capability.modes,
                        capability.reference_types, model_id=str(preset_info.get("model_family", "")),
                        paid=capability.paid, available=capability.available, detail=capability.detail,
                    )
                found.append((capability, {
                    "endpoint": endpoint, "workflow_path": workflow_path,
                    "preset": preset,
                    "workflow": workflow,
                    "allow_remote": bool(settings.get("allow_remote_comfy", False)),
                }))
            except (OSError, ValueError, video.VideoGenError) as exc:
                found.append((ProviderCapabilities(
                    "comfyui_local", "ComfyUI", set(), available=False,
                    detail=str(exc),
                ), {}))
        model_id = str(settings.get("ai_video_model") or "").strip()
        if model_id and allow_network:
            model = video.model_info(model_id)
        elif model_id:
            from . import cache
            catalogue = cache.get_json("openrouter", cache.cache_key("or_video_models"), max_age=6 * 3600) or []
            model = next((item for item in catalogue if item.get("id") == model_id), None)
        else:
            model = None
        if model and config.openrouter_key():
            found.append((discover_openrouter_capabilities(model), {"model": model}))
        return found

    def generate(
        self,
        provider: ProviderCapabilities,
        provider_config: dict,
        request: VideoGenerationRequest,
        out_path: Path,
        *,
        should_cancel=None,
        log=None,
        poll_timeout: float = 900,
    ) -> dict:
        from . import comfyui_bridge, video

        validate_request_for_provider(request, provider)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if provider.provider_id.startswith("comfyui_"):
            endpoint = provider_config["endpoint"]
            if provider.provider_id == "comfyui_remote":
                comfyui_bridge.validate_endpoint(
                    endpoint, allow_remote=bool(provider_config.get("allow_remote", False))
                )
            workflow = _replace_workflow_prompts(provider_config["workflow"], request)
            references = request.references
            if request.source_video and not references.source_video:
                references = references.model_copy(update={"source_video": request.source_video})
            workflow = _patch_comfy_references(
                workflow, references, endpoint,
                remote=provider.provider_id == "comfyui_remote",
            )
            result = video.generate_comfy_clip(
                endpoint, workflow, out_path, poll_timeout=poll_timeout,
                should_cancel=should_cancel, log=log,
            )
            result.update({"provider": provider.provider_id, "path": str(out_path), "model": provider.model_id})
            return result
        if provider.provider_id == "openrouter":
            model_id = provider.model_id
            prompt = request.formatted_prompt()
            if request.negative_prompt.strip():
                prompt += f"\nAvoid depicting: {request.negative_prompt.strip()}"
            result = video.generate_ai_clip(
                prompt, out_path, model_id, request.duration,
                request.resolution, request.aspect_ratio,
                first_frame=request.references.first_frame,
                last_frame=request.references.last_frame,
                seed=request.seed, log=log, poll_timeout=poll_timeout,
                should_cancel=should_cancel,
            )
            result.update({"provider": "openrouter", "path": str(out_path)})
            return result
        raise ValueError(f"No executable adapter is registered for provider {provider.provider_id!r}.")


def _replace_workflow_prompts(workflow: dict, request: VideoGenerationRequest) -> dict:
    from . import comfyui_bridge

    updated = comfyui_bridge._replace_prompt(workflow, request.formatted_prompt())
    negative_ids = set()
    for node in updated.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key, value in inputs.items():
            if str(key).casefold() in ("negative", "negative_prompt") and isinstance(value, (list, tuple)) and value:
                negative_ids.add(str(value[0]))
    changed = False
    for node_id, node in updated.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        class_type = str(node.get("class_type", "")).casefold()
        for key, value in list(inputs.items()):
            key_lower = str(key).casefold()
            if request.negative_prompt and "negative" in key_lower and isinstance(value, str):
                inputs[key] = request.negative_prompt
                changed = True
            elif request.negative_prompt and (
                    str(node_id) in negative_ids or "negative" in class_type or "negative" in str(node_id).casefold()) \
                    and key_lower in ("text", "prompt") and isinstance(value, str):
                inputs[key] = request.negative_prompt
                changed = True
            if request.seed is not None and "seed" in key_lower and isinstance(value, (int, float)):
                inputs[key] = int(request.seed) % 2 ** 31
    if request.negative_prompt and not changed:
        raise ValueError("The ComfyUI workflow has no identifiable negative-prompt input.")
    return updated


def _patch_comfy_references(workflow: dict, references: ReferenceImages, endpoint: str, *, remote: bool) -> dict:
    from . import comfyui_bridge

    updated = {key: {**node, "inputs": dict(node.get("inputs") or {})}
               for key, node in workflow.items() if isinstance(node, dict)}
    images = references.image_paths()
    if images:
        available = []
        for node_id, node in updated.items():
            class_type = str(node.get("class_type", "")).casefold()
            inputs = node["inputs"]
            if "loadimage" not in class_type and not any("image" in str(key).casefold()
                                                         for key in inputs):
                continue
            for key, value in inputs.items():
                if isinstance(value, (str, type(None))) and (
                    "image" in str(key).casefold() or "frame" in str(key).casefold()
                ):
                    available.append((node_id, key, str(key).casefold()))
        claimed = set()
        for role, path in images:
            role_tokens = {
                "first_frame": ("first", "start", "init"),
                "last_frame": ("last", "end", "final"),
                "character": ("character", "subject", "person"),
                "environment": ("environment", "location", "scene"),
                "object": ("object", "prop", "item"),
                "style": ("style", "reference"),
                "composition": ("composition", "layout", "pose"),
            }[role]
            matches = [(node_id, key, name) for node_id, key, name in available
                       if any(token in name for token in role_tokens) and (node_id, key) not in claimed]
            if not matches and role == "first_frame":
                matches = [(node_id, key, name) for node_id, key, name in available
                           if (node_id, key) not in claimed]
            if not matches:
                raise ValueError(
                    f"The ComfyUI workflow has no input explicitly mapped for the {role.replace('_', ' ')} reference."
                )
            # A role must resolve to one loader; do not silently broadcast a frame to unrelated inputs.
            node_id, key, _ = matches[0]
            updated[node_id]["inputs"][key] = comfyui_bridge._upload_input(endpoint, path)
            claimed.add((node_id, key))
    source_video = references.source_video
    if source_video:
        if remote:
            raise ValueError("Video-to-video source paths are not uploaded to remote ComfyUI; use a compatible local workflow.")
        changed = False
        for node in updated.values():
            if not isinstance(node, dict):
                continue
            class_type = str(node.get("class_type", "")).casefold()
            for key in node["inputs"]:
                key_lower = str(key).casefold()
                video_loader = "loadvideo" in class_type or "load_video" in class_type
                video_path_input = key_lower in (
                    "video", "video_path", "videopath", "input_video", "source_video", "video_file",
                )
                loader_path_input = video_loader and key_lower in ("video", "path", "filename", "file")
                if (video_path_input or loader_path_input) and isinstance(node["inputs"][key], str):
                    value = node["inputs"][key]
                    node["inputs"][key] = str(source_video)
                    changed = True
        if not changed:
            raise ValueError("The ComfyUI workflow does not expose a source-video input.")
    return updated
