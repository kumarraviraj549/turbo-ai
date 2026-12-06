"""Local, provider-free checks for scene-image resolution, blur, duplicates, and character references."""
import importlib.util
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageFilter, ImageStat
import cv2
import numpy as np
import requests

_FACE_MODEL_LOCK = threading.RLock()
_FACE_MODEL = None


def face_identity_status(enabled: bool = True) -> dict:
    """Report local InsightFace/model availability without fetching model weights."""
    if not enabled:
        return {"state": "Disabled", "available": False, "detail": "Enable local face identity QA to use it."}
    if importlib.util.find_spec("insightface") is None:
        return {"state": "Not Installed", "available": False, "detail": "Install InsightFace manually to enable it."}
    model_dir = Path.home() / ".insightface" / "models" / "buffalo_l"
    local_models = list(model_dir.glob("*.onnx")) if model_dir.is_dir() else []
    if len(local_models) < 2:
        return {
            "state": "Models Not Installed", "available": False,
            "detail": "Buffalo_L weights are not present locally; TubeForge will not download them.",
        }
    return {"state": "Ready", "available": True, "detail": f"Using {len(local_models)} local Buffalo_L model files."}


def _face_analyzer():
    global _FACE_MODEL
    status = face_identity_status()
    if not status["available"]:
        return None
    with _FACE_MODEL_LOCK:
        if _FACE_MODEL is None:
            from insightface.app import FaceAnalysis
            root = Path.home() / ".insightface"
            _FACE_MODEL = FaceAnalysis(
                name="buffalo_l", root=str(root),
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            _FACE_MODEL.prepare(ctx_id=-1, det_size=(640, 640))
        return _FACE_MODEL


def _face_embeddings(image_path: Path, analyzer) -> List[np.ndarray]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        return []
    found = []
    for face in analyzer.get(frame):
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
        if embedding is None:
            continue
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if vector.size and norm > 1e-8 and np.all(np.isfinite(vector)):
            found.append(vector / norm)
    return found


def verify_face_identity(
    image_path: Path,
    character_references: Dict[str, Sequence[Path]],
    min_similarity: float = 0.45,
    analyzer=None,
) -> dict:
    """Compare detected scene faces to each assigned character's local reference embeddings."""
    status = face_identity_status()
    if not status["available"] and analyzer is None:
        return {"status": status["state"].casefold().replace(" ", "_"), "checked": False,
                "detail": status["detail"], "characters": []}
    try:
        analyzer = analyzer or _face_analyzer()
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        return {"status": "not_available", "checked": False,
                "detail": f"Local face analyzer could not start: {exc}", "characters": []}
    if analyzer is None:
        return {"status": "not_available", "checked": False, "detail": "Face analyzer is unavailable.",
                "characters": []}
    try:
        scene_faces = _face_embeddings(Path(image_path), analyzer)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        return {"status": "not_available", "checked": False,
                "detail": f"Local face analysis failed: {exc}", "characters": []}
    if not scene_faces:
        return {"status": "no_scene_faces", "checked": True, "detail": "No face was detected in the generated image.",
                "characters": []}
    threshold = float(np.clip(min_similarity, 0.0, 1.0))
    rows = []
    for name, paths in character_references.items():
        references = []
        for path in paths:
            reference_path = Path(path)
            if reference_path.is_file():
                try:
                    references.extend(_face_embeddings(reference_path, analyzer))
                except (OSError, RuntimeError, ValueError):
                    continue
        if not references:
            rows.append({"character": name, "status": "no_reference_face", "similarity": None,
                         "passed": None})
            continue
        score = max(float(np.dot(scene_face, reference))
                    for scene_face in scene_faces for reference in references)
        rows.append({
            "character": name, "status": "passed" if score >= threshold else "drift",
            "similarity": round(score, 4), "threshold": threshold, "passed": score >= threshold,
        })
    checked = [row for row in rows if row["passed"] is not None]
    if not checked:
        result_status = "no_reference_faces"
    else:
        result_status = "passed" if all(row["passed"] for row in checked) else "drift"
    return {
        "status": result_status, "checked": bool(checked), "threshold": threshold,
        "scene_face_count": len(scene_faces), "characters": rows,
    }


def _dhash(path: Path) -> int:
    image = Image.open(path).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(image.tobytes())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def inspect_project(
    plan, scene_states: Dict, character_refs: Dict, target_size: Tuple[int, int],
    include_video: bool = False, enable_face_identity: bool = False,
    min_face_similarity: float = 0.45, enable_vision_critic: bool = False,
    vision_model: str = "",
) -> Dict:
    """Returns actionable warnings without uploading images or blocking the render."""
    issues: List[str] = []
    checked = []
    hashes = []
    target_w, target_h = target_size
    for index, scene in enumerate(plan.scenes, 1):
        state = scene_states.get(scene.id) or {}
        raw_path = state.get("locked_image") or state.get("image")
        if not raw_path or not Path(raw_path).is_file():
            continue
        path = Path(raw_path)
        try:
            with Image.open(path) as source:
                width, height = source.size
                gray = source.convert("L").resize((256, 144), Image.Resampling.LANCZOS)
                edge_spread = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0]
            digest = _dhash(path)
        except (OSError, ValueError):
            issues.append(f"Scene {index} ({scene.title}): image could not be decoded.")
            continue
        scene_issues = []
        if width < target_w * 0.75 or height < target_h * 0.75:
            scene_issues.append(f"source is {width}x{height}, below the target's 75% threshold")
        if edge_spread < 5.0:
            scene_issues.append("image has very little edge detail; check for blur or a blank frame")
        for other_index, other_title, other_hash in hashes:
            if (digest ^ other_hash).bit_count() <= 4:
                scene_issues.append(f"looks nearly identical to Scene {other_index} ({other_title})")
                break
        hashes.append((index, scene.title or f"Scene {index}", digest))
        checked.append({"scene": index, "title": scene.title, "width": width, "height": height,
                        "edge_detail": round(edge_spread, 1), "issues": scene_issues})
        issues.extend(f"Scene {index} ({scene.title}): {message}." for message in scene_issues)

    appearances = {}
    for scene in plan.scenes:
        for name in scene.characters:
            appearances[name.casefold()] = appearances.get(name.casefold(), 0) + 1
    refs = {str(name).casefold(): path for name, path in character_refs.items()
            if path and Path(path).is_file()}
    identity_status = face_identity_status(enable_face_identity)
    identity_checks = []
    vision_checks = []
    for scene in plan.scenes:
        for name in scene.characters:
            key = name.casefold()
            if appearances.get(key, 0) > 1 and key not in {item.casefold() for item in refs}:
                issues.append(f"Character {name} appears in multiple scenes without a reference image; "
                              "visual consistency may drift.")
                appearances[key] = 0
        state = scene_states.get(scene.id) or {}
        raw_path = state.get("locked_image") or state.get("image")
        if not raw_path or not Path(raw_path).is_file():
            continue
        assigned_refs = {
            name: [Path(refs[name.casefold()])] for name in scene.characters
            if name.casefold() in {item.casefold() for item in refs}
        }
        if enable_face_identity:
            identity = verify_face_identity(
                Path(raw_path), assigned_refs, min_similarity=min_face_similarity,
            )
            identity_checks.append({"scene_id": scene.id, "scene": scene.title, **identity})
            for row in identity.get("characters", []):
                if row.get("similarity") is not None:
                    issues.append(
                        f"Scene {scene.title}: {row['character']} face similarity "
                        f"{row['similarity']:.3f} (minimum {row['threshold']:.2f})."
                    ) if not row.get("passed") else None
        if enable_vision_critic:
            try:
                from . import local_ai
                critique = local_ai.ollama_vision_critic(
                    Path(raw_path), vision_model,
                    "Review this film frame for visible hand deformation, wrong character count, "
                    "and mismatch with the scene environment. Return JSON with keys "
                    "deformed_hands (boolean), wrong_character_count (boolean), "
                    "environment_mismatch (boolean), notes (string), confidence (0 to 1).",
                )
                vision_checks.append({"scene_id": scene.id, "scene": scene.title, **critique})
                for issue in critique.get("issues", []):
                    issues.append(f"Scene {scene.title}: vision critic: {issue}")
            except (OSError, RuntimeError, TypeError, ValueError, requests.RequestException) as exc:
                vision_checks.append({
                    "scene_id": scene.id, "scene": scene.title,
                    "status": "unavailable", "detail": str(exc),
                })

    expected_stills = sum(scene.source in ("original_motion", "ai_image") for scene in plan.scenes)
    if len(checked) < expected_stills:
        issues.append(f"Only {len(checked)} of {expected_stills} generated scene stills were available to inspect.")
    if not checked:
        issues.append("No scene stills were available to inspect.")
    video_checks = []
    if include_video:
        for index, scene in enumerate(plan.scenes, 1):
            state = scene_states.get(scene.id) or {}
            clip = next(
                (path for path in (state.get("clip"), getattr(scene, "hero_clip", ""))
                 if path and Path(path).is_file()),
                "",
            )
            if not clip:
                continue
            report = inspect_clip(Path(clip), max_samples=24)
            video_checks.append({
                "scene_id": scene.id, "scene": scene.title or f"Scene {index}",
                "path": str(clip), **report,
            })
            issues.extend(
                f"Scene {index} ({scene.title}): {message}"
                for message in report["issues"]
            )
    return {
        "status": "review" if issues or not checked else "passed",
        "checked_scenes": len(checked), "scenes": checked,
        "video_checks": video_checks, "issues": issues,
        "face_identity": {
            **identity_status, "threshold": float(np.clip(min_face_similarity, -1.0, 1.0)),
            "scenes": identity_checks,
        },
        "vision_critic": {
            "state": "Enabled" if enable_vision_critic else "Disabled",
            "model": vision_model if enable_vision_critic else "",
            "scenes": vision_checks,
        },
        "confidence": 0.55,
        "scope": "local image heuristics; not semantic or face-recognition analysis",
    }


def inspect_clip(video_path: Path, max_samples: int = 24) -> dict:
    """Sample a clip for decode, blur, frozen-frame and large luminance-jump heuristics."""
    video_path = Path(video_path)
    if not video_path.is_file():
        return {"status": "fail", "issues": ["Video clip is missing."], "checks": {}}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {"status": "fail", "issues": ["Video clip could not be decoded."], "checks": {}}
    try:
        frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sample_count = min(max(1, int(max_samples)), max(1, frame_count))
        positions = np.linspace(0, max(0, frame_count - 1), sample_count, dtype=int)
        frames = []
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            blur_score = float(cv2.Laplacian(small, cv2.CV_64F).var())
            frames.append((small, float(small.mean()) / 255.0, blur_score))
    finally:
        capture.release()
    issues = []
    if not frames:
        return {
            "status": "fail", "issues": ["Video clip contains no sampled decodable frames."],
            "checks": {"width": width, "height": height, "sampled_frames": 0},
            "confidence": 0.95,
        }
    blur_scores = [item[2] for item in frames]
    differences = [
        float(cv2.absdiff(left[0], right[0]).mean()) / 255.0
        for left, right in zip(frames, frames[1:])
    ]
    luminance_jumps = [abs(left[1] - right[1]) for left, right in zip(frames, frames[1:])]
    if float(np.median(blur_scores)) < 18.0:
        issues.append("Sampled frames have low edge detail; check for blur or intentionally soft focus.")
    if len(differences) >= 3 and sum(value < 0.0015 for value in differences) >= 3:
        issues.append("Several sampled frames are nearly identical; verify that motion is intentional.")
    if luminance_jumps and float(np.percentile(luminance_jumps, 95)) > 0.28:
        issues.append("Large sampled brightness jumps may indicate flicker or abrupt exposure changes.")
    return {
        "status": "review" if issues else "passed",
        "issues": issues,
        "checks": {
            "width": width, "height": height, "frames": frame_count,
            "sampled_frames": len(frames),
            "median_laplacian_variance": round(float(np.median(blur_scores)), 2),
            "near_identical_sample_pairs": sum(value < 0.0015 for value in differences),
            "p95_luminance_jump": round(float(np.percentile(luminance_jumps, 95)), 4)
            if luminance_jumps else 0.0,
        },
        "confidence": 0.55,
        "note": "Heuristic only; intentional static shots, soft focus and cuts can trigger warnings.",
    }


def inspect_render(video_path: Path) -> dict:
    """Concrete local QA: decodeability, average black-frame ratio, and per-frame clipping."""
    video_path = Path(video_path)
    if not video_path.is_file():
        return {"status": "fail", "issues": ["Rendered video file is missing."], "checks": {}}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {"status": "fail", "issues": ["Rendered video could not be decoded."], "checks": {}}
    total = 0
    black = 0
    clipped = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        total += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        if mean < 2.0:
            black += 1
        clipped += int(float(np.mean((gray <= 1) | (gray >= 254))) > 0.02)
    capture.release()
    black_ratio = black / max(1, total)
    issues = []
    if total < 1:
        issues.append("Rendered video contains no decodable frames.")
    if black_ratio > 0.02:
        issues.append(f"{black_ratio:.1%} of frames are nearly black.")
    if clipped:
        issues.append(f"{clipped} frames contain notable shadow/highlight clipping.")
    return {"status": "review" if issues else "passed", "issues": issues,
            "checks": {"frames": total, "black_ratio": round(black_ratio, 4), "clipped_frames": clipped}}


def inspect_subtitle_drift(alignment_words: list, subtitle_chunks: list, duration: float) -> dict:
    """Check that generated subtitle boundaries stay inside aligned media timing."""
    issues = []
    if not alignment_words:
        return {"status": "review", "issues": ["No word alignment available for subtitle drift check."],
                "checks": {}}
    drift = 0.0
    for chunk in subtitle_chunks:
        start = float(getattr(chunk, "start", 0.0))
        end = float(getattr(chunk, "end", 0.0))
        drift = max(drift, max(0.0, -start), max(0.0, end - duration))
    if drift > 0.25:
        issues.append(f"Subtitle timing exceeds media bounds by {drift:.2f}s.")
    return {"status": "review" if issues else "passed", "issues": issues,
            "checks": {"max_boundary_drift": round(drift, 4)}}
