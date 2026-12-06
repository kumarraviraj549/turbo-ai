"""Modular workflows and FFmpeg fallbacks for the advanced studio feature set."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from PIL import Image, ImageDraw

MOTION_PATH_PRESETS = {
    "straight": {"kind": "linear", "speed": "constant", "camera": False},
    "curve": {"kind": "bezier", "speed": "smooth", "camera": False},
    "orbit": {"kind": "orbit", "speed": "constant", "camera": True},
    "tracking": {"kind": "tracking", "speed": "follow", "camera": True},
    "entrance": {"kind": "bezier", "speed": "ease_in", "camera": False},
    "exit": {"kind": "bezier", "speed": "ease_out", "camera": False},
}

OUTPAINT_TARGETS = {
    "16:9 to 9:16": (9, 16),
    "9:16 to 16:9": (16, 9),
    "1:1 to 16:9": (16, 9),
    "1:1 to 9:16": (9, 16),
    "16:9 to 21:9": (21, 9),
}


def create_binary_region_mask(width: int, height: int, left_percent: float, top_percent: float,
                              width_percent: float, height_percent: float, output: Path) -> Path:
    """Write a black/white PNG mask for the selected rectangular keyframe edit region."""
    width, height = int(width), int(height)
    values = (left_percent, top_percent, width_percent, height_percent)
    if width <= 0 or height <= 0 or any(not 0 <= float(value) <= 100 for value in values):
        raise ValueError("Mask dimensions and region percentages are out of range.")
    if float(width_percent) <= 0 or float(height_percent) <= 0:
        raise ValueError("Mask region width and height must be greater than zero.")
    x0 = min(width - 1, int(width * float(left_percent) / 100))
    y0 = min(height - 1, int(height * float(top_percent) / 100))
    x1 = min(width - 1, x0 + max(1, int(width * float(width_percent) / 100)))
    y1 = min(height - 1, y0 + max(1, int(height * float(height_percent) / 100)))
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).rectangle((x0, y0, x1, y1), fill=255)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".part.png")
    image.save(temporary, format="PNG")
    temporary.replace(output)
    return output


def calculate_outpaint_canvas(width: int, height: int, target_ratio: str,
                              subject_x: float = 0.5, subject_y: float = 0.5) -> Dict:
    """Calculate a non-stretching crop/pad canvas for FFmpeg fallback."""
    if width <= 0 or height <= 0:
        raise ValueError("Source dimensions must be positive.")
    if target_ratio not in OUTPAINT_TARGETS:
        raise ValueError("Unsupported outpainting target ratio.")
    rw, rh = OUTPAINT_TARGETS[target_ratio]
    source_aspect = width / height
    target_aspect = rw / rh
    if target_aspect > source_aspect:
        canvas_w = round(height * target_aspect)
        canvas_w += canvas_w % 2
        xpad = round((canvas_w - width) * min(1.0, max(0.0, subject_x)))
        xpad = min(canvas_w - width, max(0, xpad))
        return {
            "canvas": [canvas_w, height],
            "filter": f"pad={canvas_w}:{height}:{xpad}:0:color=black",
            "position": [xpad, 0],
            "stretch": False,
        }
    canvas_h = round(width / target_aspect)
    canvas_h += canvas_h % 2
    ypad = round((canvas_h - height) * min(1.0, max(0.0, subject_y)))
    ypad = min(canvas_h - height, max(0, ypad))
    return {
        "canvas": [width, canvas_h],
        "filter": f"pad={width}:{canvas_h}:0:{ypad}:color=black",
        "position": [0, ypad],
        "stretch": False,
    }

ENHANCEMENT_PRESETS = {
    "Natural cinematic": {"denoise": 3, "sharpen": 5, "interpolation": "none", "upscale": False},
    "Documentary": {"denoise": 5, "sharpen": 4, "interpolation": "none", "upscale": False},
    "Clean commercial": {"denoise": 7, "sharpen": 7, "interpolation": "none", "upscale": False},
    "Film-like": {"denoise": 2, "sharpen": 3, "interpolation": "none", "upscale": False},
    "High-detail": {"denoise": 1, "sharpen": 9, "interpolation": "none", "upscale": True},
    "Low-light enhancement": {"denoise": 9, "sharpen": 5, "interpolation": "none", "upscale": False},
}


def interpolate_motion_keyframes(
    keyframes: Sequence[Dict],
    sample_count: int,
    kind: str = "bezier",
) -> List[Dict]:
    """Interpolate a bounded set of normalized 2-D keyframes for preview and export."""
    if sample_count < 2:
        raise ValueError("Motion preview requires at least two samples.")
    points = [dict(item) for item in keyframes]
    if len(points) < 2:
        raise ValueError("A motion path requires at least two keyframes.")
    normalized = []
    for point in points:
        normalized.append({
            "x": min(1.0, max(0.0, float(point.get("x", 0.0)))),
            "y": min(1.0, max(0.0, float(point.get("y", 0.0)))),
        })
    if kind == "orbit" and len(normalized) >= 2:
        cx = sum(point["x"] for point in normalized) / len(normalized)
        cy = sum(point["y"] for point in normalized) / len(normalized)
        import math
        return [
            {
                "x": round(cx + 0.35 * math.cos(2 * math.pi * i / max(1, sample_count - 1)), 6),
                "y": round(cy + 0.35 * math.sin(2 * math.pi * i / max(1, sample_count - 1)), 6),
            }
            for i in range(sample_count)
        ]
    output = []
    for index in range(sample_count):
        t = index / (sample_count - 1)
        segment = min(len(normalized) - 2, int(t * (len(normalized) - 1)))
        local = t * (len(normalized) - 1) - segment
        left = normalized[segment]
        right = normalized[segment + 1]
        if kind == "bezier":
            local = local * local * (3.0 - 2.0 * local)
        output.append({
            "x": round(left["x"] + (right["x"] - left["x"]) * local, 6),
            "y": round(left["y"] + (right["y"] - left["y"]) * local, 6),
        })
    return output


def save_motion_template(project, name: str, keyframes: Sequence[Dict], preset: str = "straight") -> Dict:
    """Persist a reusable template without modifying a scene."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("Motion template name is required.")
    template = {
        "id": uuid.uuid4().hex[:12],
        "name": name[:80],
        "preset": preset if preset in MOTION_PATH_PRESETS else "straight",
        "keyframes": [dict(item) for item in keyframes],
    }
    templates = project.data.setdefault("motion_path_templates", [])
    templates.append(template)
    project.data["motion_path_templates"] = templates[-50:]
    project.save()
    return template


def probe_video(path: Path) -> Dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video is missing: {path}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("FFprobe is required for media analysis.")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-500:] or "FFprobe could not decode the video.")
    streams = json.loads(result.stdout or "{}").get("streams") or []
    if not streams:
        raise RuntimeError("The file contains no decodable video stream.")
    return streams[0]


def outpaint_fallback(
    source: Path,
    output: Path,
    target_ratio: str,
    subject_x: float = 0.5,
    subject_y: float = 0.5,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Dict:
    """FFmpeg crop/pad fallback. It never stretches the source and preserves original copy."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError("Source video is missing.")
    if target_ratio not in OUTPAINT_TARGETS:
        raise ValueError("Unsupported outpainting target ratio.")
    if should_cancel and should_cancel():
        raise RuntimeError("Outpainting cancelled.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for outpainting fallback.")
    stream = probe_video(source)
    width, height = int(stream["width"]), int(stream["height"])
    canvas = calculate_outpaint_canvas(
        width, height, target_ratio, subject_x=subject_x, subject_y=subject_y,
    )
    canvas_w, canvas_h = canvas["canvas"]
    canvas_filter = canvas["filter"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".part.mp4")
    result = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(source), "-vf",
         canvas_filter, "-map", "0:v:0",
         "-map", "0:a?", "-c:v", "libx264", "-c:a", "aac", "-movflags", "+faststart",
         str(temporary)],
        capture_output=True, text=True, timeout=3600, check=False,
    )
    if result.returncode or not temporary.is_file():
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(result.stderr[-500:] or "FFmpeg outpainting fallback failed.")
    temporary.replace(output)
    return {"source": str(source), "output": str(output), "target": target_ratio,
            "source_size": [width, height], "canvas": [canvas_w, canvas_h],
            "mode": "ffmpeg-fallback", "stretch": False}


def create_edit_version(project, scene_id: str, source: Path, operation: str,
                        prompt: str = "", output: Optional[Path] = None,
                        mask_path: Optional[Path] = None) -> Dict:
    """Create a reviewable edit record while retaining the source clip unchanged."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError("Object-edit source video is missing.")
    if mask_path is not None and not Path(mask_path).is_file():
        raise FileNotFoundError("Keyframe region mask is missing.")
    scene_dir = project.dir / "advanced_edits" / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)
    if output is None:
        output = scene_dir / f"{operation}-{uuid.uuid4().hex[:8]}{source.suffix}"
    record = {
        "id": uuid.uuid4().hex[:12],
        "scene_id": scene_id,
        "operation": operation,
        "prompt": prompt,
        "source": str(source),
        "mask_path": str(Path(mask_path)) if mask_path else "",
        "path": str(output),
        "status": "planned",
        "approved": False,
    }
    state = project.state(scene_id)
    history = state.setdefault("advanced_edit_history", [])
    history.append(record)
    project.save()
    return record


def approve_edit_version(project, scene_id: str, edit_id: str) -> Dict:
    state = project.state(scene_id)
    history = state.setdefault("advanced_edit_history", [])
    match = next((item for item in history if item.get("id") == edit_id), None)
    if not match:
        raise ValueError("Unknown edit version.")
    for item in history:
        item["approved"] = item.get("id") == edit_id
    match["status"] = "approved"
    project.save()
    return match


def restore_edit_source(project, scene_id: str) -> Optional[str]:
    state = project.state(scene_id)
    history = state.setdefault("advanced_edit_history", [])
    approved = [item for item in history if item.get("approved")]
    if approved:
        approved[-1]["status"] = "restored"
        approved[-1]["approved"] = False
    project.save()
    source = next((item.get("source") for item in reversed(history) if item.get("source")), None)
    return source


def performance_animation_plan(character: Dict, performance: Dict, dialogue: str = "",
                               consent_acknowledged: bool = False) -> Dict:
    """Return a capability-aware plan; never claim unsupported model transfer."""
    if performance.get("real_person") and not consent_acknowledged:
        raise ValueError("Real-person performance transfer requires explicit consent acknowledgement.")
    return {
        "character": character,
        "performance": performance,
        "dialogue": dialogue,
        "supported_capabilities": [
            "reference selection", "motion preview", "dialogue alignment",
            "lipsync workflow", "generated variation comparison",
        ],
        "not_claimed": "Actual face/body transfer is available only through a workflow exposing the required inputs.",
        "consent": bool(consent_acknowledged),
    }


def plan_multiclip_edit(scene_ids: Sequence[str], instruction: str) -> Dict:
    instruction = str(instruction or "").strip()
    if not scene_ids:
        raise ValueError("Select at least one clip.")
    if not instruction:
        raise ValueError("Enter a natural-language editing instruction.")
    fingerprint = hashlib.sha256(json.dumps({
        "scene_ids": list(scene_ids), "instruction": instruction,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {
        "id": fingerprint,
        "scene_ids": list(scene_ids),
        "instruction": instruction,
        "actions": [
            {"kind": "sequence_review", "target": "selected_clips"},
            {"kind": "apply_instruction", "target": "candidate_versions"},
            {"kind": "user_approval", "target": "selected_clips"},
        ],
        "preserve_originals": True,
        "status": "planned",
    }


def synchronized_audio_report(video_path: Path, audio_path: Optional[Path] = None) -> Dict:
    stream = probe_video(video_path)
    report = {
        "video": str(video_path),
        "audio": str(audio_path) if audio_path else "",
        "checks": {
            "video_stream": True,
            "duration": stream.get("duration"),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "audio_stream_present": bool(audio_path and Path(audio_path).is_file()),
        },
        "issues": [],
    }
    if audio_path and not Path(audio_path).is_file():
        report["issues"].append("Generated audio file is missing.")
    return report


def enhancement_filter(preset: str) -> Dict:
    if preset not in ENHANCEMENT_PRESETS:
        raise ValueError("Unknown enhancement preset.")
    settings = copy.deepcopy(ENHANCEMENT_PRESETS[preset])
    denoise = settings["denoise"]
    sharpen = settings["sharpen"]
    return {
        "preset": preset,
        "ffmpeg_filter": (
            f"hqdn3d={denoise / 10:.2f}:{denoise / 10:.2f}:"
            f"{denoise / 20:.2f}:{denoise / 20:.2f},"
            f"unsharp=5:5:{sharpen / 20:.2f}:3:3:0.0"
        ),
        "settings": settings,
        "native_resolution_required": True,
    }
