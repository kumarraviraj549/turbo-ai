#!/usr/bin/env python3
"""Isolated optional local RIFE / Real-ESRGAN / optical-flow finishing worker."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(raw_path: str) -> dict:
    if not raw_path:
        return {"configured": "", "available": False}
    path = Path(raw_path).expanduser()
    if not path.is_file():
        return {"configured": str(path), "available": False}
    return {
        "configured": str(path.resolve()),
        "available": True,
        "size": path.stat().st_size,
        "sha256": _file_hash(path),
    }


def _frame_rate(path: Path, fallback: int) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    try:
        numerator, denominator = result.stdout.strip().split("/", 1)
        value = float(numerator) / float(denominator)
        return value if value > 0 else float(fallback)
    except (ValueError, ZeroDivisionError):
        return float(fallback)


def _extract_frames(source: Path, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(source), "-map", "0:v:0",
         "-fps_mode", "passthrough", "-start_number", "0", str(directory / "%08d.png")],
        capture_output=True, text=True, timeout=1800, check=False,
    )
    if result.returncode or not list(directory.glob("*.png")):
        raise RuntimeError(f"Could not extract frames for neural finishing: {result.stderr[-400:]}")


def _optical_flow_blur(source: Path, output: Path, fps: int, working: Path) -> None:
    import cv2
    import numpy as np

    frames_dir = working / "flow_frames"
    _extract_frames(source, frames_dir)
    frame_paths = sorted(frames_dir.glob("*.png"))
    if len(frame_paths) < 2:
        raise RuntimeError("Optical-flow blur requires at least two decodable frames.")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError("Optical-flow blur could not read the first frame.")
    height, width = first.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    output_dir = working / "blurred_frames"
    output_dir.mkdir()
    previous_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(output_dir / frame_paths[0].name), first)
    for index, frame_path in enumerate(frame_paths[1:], 1):
        current = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if current is None or current.shape[:2] != (height, width):
            raise RuntimeError(f"Optical-flow blur could not read frame {index}.")
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0,
        )
        warped = cv2.remap(
            current, xx - flow[..., 0] * 0.5, yy - flow[..., 1] * 0.5,
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        blended = cv2.addWeighted(current, 0.55, warped, 0.45, 0)
        if not cv2.imwrite(str(output_dir / frame_path.name), blended):
            raise RuntimeError(f"Could not write optical-flow frame {index}.")
        previous_gray = current_gray
    rate = _frame_rate(source, fps)
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", f"{rate:.6f}", "-start_number", "0",
         "-i", str(output_dir / "%08d.png"), "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(output)],
        capture_output=True, text=True, timeout=1800, check=False,
    )
    if result.returncode or not output.is_file():
        raise RuntimeError(f"Could not encode optical-flow motion blur: {result.stderr[-400:]}")


def _codeformer_executable():
    raw = os.environ.get("CODEFORMER_EXECUTABLE", "")
    if not raw:
        return None
    executable = Path(raw).expanduser()
    if executable.is_file() and os.environ.get("CODEFORMER_WEIGHTS"):
        weights = Path(os.environ["CODEFORMER_WEIGHTS"]).expanduser()
        if weights.is_file():
            return executable
    return None


def _apply_codeformer(source: Path, output: Path, fidelity: float, working: Path) -> bool:
    executable = _codeformer_executable()
    if executable is None:
        return False
    input_dir = working / "codeformer_input"
    output_dir = working / "codeformer_output"
    _extract_frames(source, input_dir)
    output_dir.mkdir()
    weights = str(Path(os.environ["CODEFORMER_WEIGHTS"]).expanduser())
    command = [str(executable), "-i", str(input_dir), "-o", str(output_dir),
               "-w", f"{max(0.55, min(0.70, fidelity)):.2f}", "--weights", weights]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=2400, check=False,
        cwd=str(executable.parent),
    )
    output_frames = sorted(output_dir.glob("*.png"))
    if result.returncode or not output_frames:
        raise RuntimeError(f"Local CodeFormer restoration failed: {result.stderr[-400:]}")
    rate = _frame_rate(source, 24)
    rebuilt = working / "codeformer.mp4"
    encoded = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", f"{rate:.6f}", "-start_number", "0",
         "-i", str(output_dir / "%08d.png"), "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(rebuilt)],
        capture_output=True, text=True, timeout=1800, check=False,
    )
    if encoded.returncode or not rebuilt.is_file():
        raise RuntimeError(f"Could not encode CodeFormer output: {encoded.stderr[-400:]}")
    shutil.copyfile(rebuilt, output)
    return True


def process(config: dict) -> dict:
    from tubeforge import render

    source = Path(config["input"])
    cache_dir = Path(config["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
        "fps": int(config["fps"]), "upscale": bool(config.get("upscale")),
        "interpolation": str(config.get("interpolation", "none")),
        "motion_blur": bool(config.get("motion_blur")),
        "codeformer": bool(config.get("codeformer")),
        "codeformer_fidelity": round(float(config.get("codeformer_fidelity", 0.65)), 3),
    }
    tools = render.detect_vulkan_tools()
    tool_identities = {name: _file_identity(path) for name, path in tools.items()}
    key = hashlib.sha256(
        json.dumps({"source": _file_hash(source), "parameters": parameters,
                    "tools": tool_identities,
                    "codeformer_executable": _file_identity(os.environ.get("CODEFORMER_EXECUTABLE", "")),
                    "codeformer_weights": _file_identity(os.environ.get("CODEFORMER_WEIGHTS", ""))},
                   sort_keys=True).encode("utf-8")
    ).hexdigest()
    cached = cache_dir / f"neural_finish_{key[:24]}.mp4"
    if cached.is_file() and render.video_is_decodable(cached):
        return {"output": str(cached), "applied": True, "cached": True, "warnings": []}
    warnings = []
    with tempfile.TemporaryDirectory(prefix="_neural_finish_", dir=cache_dir) as directory:
        work = Path(directory)
        current, base_result = render.vulkan_video_postprocess(
            source, work / "vulkan_cache", parameters["fps"],
            upscale=parameters["upscale"], interpolation=parameters["interpolation"],
        )
        warnings.extend(base_result.get("warnings", []))
        blur_applied = False
        codeformer_applied = False
        if parameters["codeformer"]:
            restored = work / "restored.mp4"
            codeformer_applied = _apply_codeformer(
                current, restored, parameters["codeformer_fidelity"], work,
            )
            if codeformer_applied:
                current = restored
            else:
                warnings.append(
                    "CodeFormer is unavailable; set CODEFORMER_EXECUTABLE and a local CODEFORMER_WEIGHTS file."
                )
        if parameters["motion_blur"]:
            blurred = work / "motion_blur.mp4"
            _optical_flow_blur(current, blurred, parameters["fps"], work)
            current = blurred
            blur_applied = True
        applied = bool(base_result.get("applied") or blur_applied or codeformer_applied)
        if not applied:
            return {"output": str(source), "applied": False, "cached": False, "warnings": warnings}
        temporary = cached.with_name(cached.stem + ".part.mp4")
        shutil.copyfile(current, temporary)
        temporary.replace(cached)
    return {"output": str(cached), "applied": True, "cached": False, "warnings": warnings}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: neural_finish_worker.py CONFIG.json")
    config_path = Path(sys.argv[1])
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        print(json.dumps(process(config), sort_keys=True))
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
