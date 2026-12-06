"""Named, user-workflow-backed ComfyUI profiles and scene image/lip-sync actions."""
import copy
import hashlib
import ipaddress
import json
import mimetypes
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
from urllib.parse import urlencode, urlparse

from PIL import Image

from . import http, video

PRESETS = {
    **json.loads(
        (Path(__file__).resolve().parent.parent / "assets" / "comfy_workflows" / "presets.json")
        .read_text(encoding="utf-8")
    )["presets"]
}


def validate_preset_catalog() -> dict:
    """Validate local preset metadata before any network capability probe is requested."""
    issues = []
    valid_kinds = {"video", "image", "image_edit", "video_edit", "lipsync"}
    for key, value in PRESETS.items():
        if not isinstance(value, dict) or not str(value.get("label", "")).strip():
            issues.append(f"{key}: missing label or preset definition")
            continue
        if value.get("kind") not in valid_kinds:
            issues.append(f"{key}: unsupported workflow kind {value.get('kind')!r}")
        if not isinstance(value.get("required_nodes", []), list):
            issues.append(f"{key}: required_nodes must be a list")
        if not isinstance(value.get("model_requirements", []), list):
            issues.append(f"{key}: model_requirements must be a list")
    return {"status": "invalid" if issues else "ready", "presets": len(PRESETS), "issues": issues}


_POSITIVE_INPUTS = {"positive", "positive_prompt"}
_NEGATIVE_INPUTS = {"negative", "negative_prompt"}


def _replace_prompt(workflow: dict, prompt: str) -> dict:
    updated = copy.deepcopy(workflow)
    candidates = {}
    for node_id, node in updated.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        class_type = str(node.get("class_type", "")).casefold()
        if not any(marker in class_type for marker in ("textencode", "prompt", "wan", "qwen")):
            continue
        prompt_inputs = [
            key for key, value in inputs.items()
            if isinstance(value, str)
            and any(token in str(key).casefold() for token in ("text", "prompt"))
            and not any(token in str(key).casefold() for token in _NEGATIVE_INPUTS)
        ]
        if prompt_inputs and "negative" not in class_type and "negative" not in str(node_id).casefold():
            candidates[str(node_id)] = (inputs, prompt_inputs)

    positive_ids, negative_ids = set(), set()
    for node in updated.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key, value in inputs.items():
            if not isinstance(value, (list, tuple)) or not value:
                continue
            linked_id = str(value[0])
            if str(key).casefold() in _POSITIVE_INPUTS:
                positive_ids.add(linked_id)
            elif str(key).casefold() in _NEGATIVE_INPUTS:
                negative_ids.add(linked_id)

    selected = positive_ids.intersection(candidates)
    if not selected:
        selected = set(candidates).difference(negative_ids)
    if not selected:
        raise ValueError("ComfyUI workflow has no recognizable positive text input to patch.")
    if len(selected) > 1 and not positive_ids:
        raise ValueError(
            "ComfyUI workflow has multiple text inputs but no positive conditioning link; "
            "cannot safely identify the positive prompt."
        )
    for node_id in selected:
        inputs, prompt_inputs = candidates[node_id]
        for key in prompt_inputs:
            inputs[key] = prompt
    return updated


def content_key(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, (str, Path)) and Path(part).is_file():
            path = Path(part)
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        else:
            digest.update(str(part).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def validate_endpoint(base_url: str, allow_remote: bool = False) -> str:
    parsed = urlparse(str(base_url or ""))
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("ComfyUI endpoint must be a valid HTTP(S) URL without embedded credentials.")
    hostname = (parsed.hostname or "").lower()
    try:
        is_loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = hostname == "localhost"
    if not is_loopback and not allow_remote:
        raise ValueError("Remote ComfyUI requires the explicit Enable remote ComfyUI setting.")
    return base_url.rstrip("/")


def load_profile(preset: str, workflow_path: Path) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"Unknown ComfyUI preset: {preset}")
    return video.import_comfy_workflow(Path(workflow_path))


def prepare_video_workflow(preset: str, workflow_path: Path, prompt: str,
                           first_frame: Optional[Path] = None, base_url: str = "") -> dict:
    if PRESETS.get(preset, {}).get("kind") != "video":
        raise ValueError("Select a video preset for ComfyUI video generation.")
    workflow = _replace_prompt(load_profile(preset, workflow_path), prompt.strip())
    if first_frame is not None:
        if not base_url:
            raise ValueError("A ComfyUI endpoint is required to upload the continuity first frame.")
        workflow = _patch_first_frame(
            workflow, _upload_input(base_url, Path(first_frame)),
        )
    return workflow


def _patch_first_frame(workflow: dict, media_name: str) -> dict:
    updated = copy.deepcopy(workflow)
    generic_loaders = []
    patched = False
    for node in updated.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        class_type = str(node.get("class_type", "")).casefold()
        inputs = node["inputs"]
        keys = [
            key for key, value in inputs.items()
            if any(token in str(key).casefold() for token in ("first_frame", "start_frame", "first_image", "start_image"))
            and isinstance(value, (str, type(None)))
        ]
        if keys:
            for key in keys:
                inputs[key] = media_name
            patched = True
        elif "loadimage" in class_type and isinstance(inputs.get("image"), (str, type(None))):
            generic_loaders.append(inputs)
    if patched:
        return updated
    if len(generic_loaders) == 1:
        generic_loaders[0]["image"] = media_name
        return updated
    if generic_loaders:
        raise ValueError(
            "ComfyUI workflow has multiple image loaders but no first-frame input; continuity cannot be bound safely."
        )
    raise ValueError("ComfyUI workflow does not expose a compatible first-frame input.")


def _upload_input(base_url: str, path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ComfyUI input media is missing: {path}")
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    with path.open("rb") as media_file:
        response = http.request(
            "comfyui", "POST", base_url + "/upload/image",
            files={"image": (path.name, media_file, mime)},
            data={"type": "input", "overwrite": "true"},
            timeout=180, retries=1,
        )
    try:
        name = response.json().get("name")
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("ComfyUI upload did not return a JSON filename.") from exc
    if not isinstance(name, str) or not name:
        raise RuntimeError("ComfyUI upload did not return an input filename.")
    return name


def _patch_media(workflow: dict, media_name: str, media_kind: str) -> dict:
    updated = copy.deepcopy(workflow)
    if media_kind == "mask":
        generic_image_loaders = []
        changed = False
        for node in updated.values():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            class_type = str(node.get("class_type", "")).casefold()
            inputs = node["inputs"]
            mask_keys = [key for key, value in inputs.items()
                         if "mask" in str(key).casefold() and isinstance(value, (str, type(None)))]
            if mask_keys:
                for key in mask_keys:
                    inputs[key] = media_name
                changed = True
            elif "loadimagemask" in class_type and "image" in inputs \
                    and isinstance(inputs.get("image"), (str, type(None))):
                inputs["image"] = media_name
                changed = True
            elif "loadimage" in class_type and "image" in inputs \
                    and isinstance(inputs.get("image"), (str, type(None))):
                generic_image_loaders.append(inputs)
        if changed:
            return updated
        if len(generic_image_loaders) == 1:
            generic_image_loaders[0]["image"] = media_name
            return updated
        if generic_image_loaders:
            raise ValueError(
                "ComfyUI workflow has multiple generic image loaders; add a mask-specific input to avoid "
                "overwriting the source image."
            )
        raise ValueError("ComfyUI workflow has no recognized mask loader input.")
    allowed = {
        "image": ("loadimage", "loadimagemask", "image"),
        "video": ("loadvideo", "videopath", "video"),
        "audio": ("loadaudio", "audiopath", "audio"),
    }[media_kind]
    fallback_key = {
        "image": "image",
        "video": "video",
        "audio": "audio",
    }[media_kind]
    changed = False
    for node in updated.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        class_type = str(node.get("class_type", "")).casefold()
        inputs = node["inputs"]
        keys = [key for key in inputs if any(token in str(key).casefold() for token in allowed[1:])]
        if any(token in class_type for token in allowed[:1]) and not keys:
            if fallback_key in inputs:
                keys = [fallback_key]
        for key in keys:
            if isinstance(inputs.get(key), (str, type(None))):
                inputs[key] = media_name
                changed = True
    if not changed:
        raise ValueError(f"ComfyUI workflow has no recognized {media_kind} loader input.")
    return updated


def _first_output(base_url: str, workflow: dict, media_keys: Tuple[str, ...],
                  timeout: float = 900, should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[dict, dict]:
    submission = video.comfy_submit(base_url, workflow)
    prompt_id = submission["prompt_id"]
    started = time.monotonic()
    history = {}
    while time.monotonic() - started < timeout:
        if should_cancel and should_cancel():
            raise RuntimeError("ComfyUI generation cancelled.")
        history = video.comfy_history(base_url, prompt_id)
        if history:
            status = history.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError("ComfyUI workflow failed.")
            outputs = history.get("outputs") or {}
            candidates = [
                item for node in outputs.values() if isinstance(node, dict)
                for key in media_keys for item in (node.get(key) or [])
                if isinstance(item, dict) and item.get("filename")
            ]
            if candidates:
                return candidates[0], {"prompt_id": prompt_id, "history": history}
        time.sleep(2.0)
    raise TimeoutError(f"ComfyUI {media_keys[0]} generation timed out.")


def _download_output(base_url: str, item: dict) -> bytes:
    query = {"filename": item["filename"]}
    if item.get("subfolder"):
        query["subfolder"] = item["subfolder"]
    if item.get("type"):
        query["type"] = item["type"]
    return http.request(
        "comfyui", "GET", base_url + "/view?" + urlencode(query),
        timeout=180, retries=1,
    ).content


def generate_surgical_edit(base_url: str, preset: str, workflow_path: Path, source_image: Path,
                           prompt: str, out_path: Path, should_cancel=None,
                           allow_remote: bool = False,
                           mask_image: Optional[Path] = None) -> Path:
    if PRESETS.get(preset, {}).get("kind") != "image_edit":
        raise ValueError("Select a FLUX Kontext or Qwen-Image-Edit profile for surgical image edits.")
    out_path = Path(out_path)
    if out_path.is_file() and out_path.stat().st_size:
        return out_path
    base_url = validate_endpoint(base_url, allow_remote)
    workflow = _replace_prompt(load_profile(preset, workflow_path), prompt.strip())
    workflow = _patch_media(workflow, _upload_input(base_url, source_image), "image")
    if mask_image is not None:
        mask_image = Path(mask_image)
        if not mask_image.is_file():
            raise FileNotFoundError(f"Keyframe region mask is missing: {mask_image}")
        workflow = _patch_media(workflow, _upload_input(base_url, mask_image), "mask")
    item, _ = _first_output(base_url, workflow, ("images",), should_cancel=should_cancel)
    data = _download_output(base_url, item)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
    temporary.write_bytes(data)
    try:
        with Image.open(temporary) as image:
            image.verify()
    except (OSError, ValueError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("ComfyUI surgical edit returned an invalid image.") from exc
    temporary.replace(out_path)
    return out_path


def generate_video_edit(base_url: str, preset: str, workflow_path: Path, source_video: Path,
                       prompt: str, out_path: Path, mask_image: Optional[Path] = None,
                       should_cancel=None, allow_remote: bool = False) -> Path:
    """Run an explicitly exported video-edit/outpainting/motion ComfyUI workflow."""
    if PRESETS.get(preset, {}).get("kind") != "video_edit":
        raise ValueError("Select a video object-edit, outpainting, or motion-control preset.")
    out_path = Path(out_path)
    if out_path.is_file() and out_path.stat().st_size:
        return out_path
    base_url = validate_endpoint(base_url, allow_remote)
    workflow = _replace_prompt(load_profile(preset, workflow_path), prompt.strip())
    workflow = _patch_media(workflow, _upload_input(base_url, source_video), "video")
    if mask_image is not None:
        workflow = _patch_media(workflow, _upload_input(base_url, Path(mask_image)), "mask")
    item, _ = _first_output(base_url, workflow, ("videos", "gifs"), should_cancel=should_cancel)
    data = _download_output(base_url, item)
    if len(data) < 10_000:
        raise RuntimeError("ComfyUI video edit returned an empty or incomplete output.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.stem + ".part.mp4")
    source_path = out_path.with_name(out_path.stem + ".source" + Path(str(item["filename"])).suffix)
    source_path.write_bytes(data)
    completed = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(source_path), "-c:v", "libx264",
         "-c:a", "aac", "-movflags", "+faststart", str(temporary)],
        capture_output=True, text=True, timeout=600, check=False,
    )
    source_path.unlink(missing_ok=True)
    if completed.returncode or not temporary.is_file() or temporary.stat().st_size < 10_000:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not normalize ComfyUI video output: {completed.stderr[-300:]}")
    temporary.replace(out_path)
    return out_path


def generate_lipsync(base_url: str, preset: str, workflow_path: Path, source_video: Path,
                     narration: Path, out_path: Path, should_cancel=None,
                     allow_remote: bool = False) -> Path:
    if PRESETS.get(preset, {}).get("kind") != "lipsync":
        raise ValueError("Select the MuseTalk or LatentSync profile for hero lip-sync.")
    out_path = Path(out_path)
    if out_path.is_file() and out_path.stat().st_size and out_path.suffix.lower() == ".mp4":
        return out_path
    base_url = validate_endpoint(base_url, allow_remote)
    workflow = load_profile(preset, workflow_path)
    video_name = _upload_input(base_url, source_video)
    audio_name = _upload_input(base_url, narration)
    workflow = _patch_media(workflow, video_name, "video")
    workflow = _patch_media(workflow, audio_name, "audio")
    item, _ = _first_output(base_url, workflow, ("videos", "gifs"), should_cancel=should_cancel)
    data = _download_output(base_url, item)
    if len(data) < 10_000:
        raise RuntimeError("ComfyUI lip-sync output is empty or incomplete.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.stem + ".part.mp4")
    source_path = out_path.with_name(out_path.stem + ".source" + Path(str(item["filename"])).suffix)
    source_path.write_bytes(data)
    completed = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(source_path), "-c:v", "libx264",
         "-c:a", "aac", "-movflags", "+faststart", str(temporary)],
        capture_output=True, text=True, timeout=600, check=False,
    )
    source_path.unlink(missing_ok=True)
    if completed.returncode or not temporary.is_file() or temporary.stat().st_size < 10_000:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not normalize ComfyUI lip-sync output: {completed.stderr[-300:]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    temporary.replace(out_path)
    return out_path


def _patch_identity_reference(workflow: dict, media_name: str) -> dict:
    updated = copy.deepcopy(workflow)
    explicit = []
    generic_loaders = []
    for node in updated.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        inputs = node["inputs"]
        class_type = str(node.get("class_type", "")).casefold()
        for key, value in inputs.items():
            token = str(key).casefold()
            if isinstance(value, (str, type(None))) and any(
                marker in token for marker in ("reference_image", "face_image", "faceid_image",
                                               "pulid_image", "ipadapter_image", "identity_image")
            ):
                explicit.append((inputs, key))
        if "loadimage" in class_type and isinstance(inputs.get("image"), (str, type(None))):
            generic_loaders.append(inputs)
    if explicit:
        for inputs, key in explicit:
            inputs[key] = media_name
        return updated
    if len(generic_loaders) == 1:
        generic_loaders[0]["image"] = media_name
        return updated
    if generic_loaders:
        raise ValueError("Identity workflow has multiple image loaders but no identity-reference input.")
    raise ValueError("Identity workflow does not expose a compatible character-reference image input.")


def generate_identity_image(base_url: str, preset: str, workflow_path: Path, reference_image: Path,
                            prompt: str, out_path: Path, should_cancel=None,
                            allow_remote: bool = False) -> Path:
    """Run an explicitly selected character-identity workflow against a local/approved ComfyUI."""
    if PRESETS.get(preset, {}).get("kind") != "image":
        raise ValueError("Select an identity or image-generation preset.")
    base_url = validate_endpoint(base_url, allow_remote)
    out_path = Path(out_path)
    workflow = _replace_prompt(load_profile(preset, workflow_path), prompt.strip())
    workflow = _patch_identity_reference(
        workflow, _upload_input(base_url, Path(reference_image)),
    )
    item, _ = _first_output(base_url, workflow, ("images",), should_cancel=should_cancel)
    data = _download_output(base_url, item)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
    temporary.write_bytes(data)
    try:
        with Image.open(temporary) as image:
            image.verify()
    except (OSError, ValueError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("ComfyUI identity workflow returned an invalid image.") from exc
    temporary.replace(out_path)
    return out_path


def discover_preset_capabilities(base_url: str, workflow_path: Optional[Path] = None,
                                 preset: Optional[str] = None,
                                 allow_remote: bool = False, timeout: float = 30) -> dict:
    """Compare installed ComfyUI nodes and an exported workflow to the named preset requirements."""
    base_url = validate_endpoint(base_url, allow_remote)
    response = http.request(
        "comfyui", "GET", base_url + "/object_info",
        timeout=max(1.0, min(30.0, float(timeout))), retries=0 if timeout <= 5 else 1,
    )
    try:
        object_info = response.json()
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("ComfyUI capability response was not valid JSON.") from exc
    if not isinstance(object_info, dict):
        raise RuntimeError("ComfyUI capability response had an unexpected shape.")
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"Unknown ComfyUI preset: {preset}")
    selected = {preset: PRESETS[preset]} if preset else PRESETS
    report = {}
    workflow = None
    if workflow_path:
        workflow = video.import_comfy_workflow(Path(workflow_path))
    for key, definition in selected.items():
        required_nodes = list(definition.get("required_nodes") or [])
        workflow_nodes = {
            str(node.get("class_type", "")) for node in (workflow or {}).values()
            if isinstance(node, dict) and node.get("class_type")
        }
        missing_nodes = [name for name in required_nodes if name not in object_info]
        missing_workflow_nodes = (
            [name for name in required_nodes if name not in workflow_nodes]
            if workflow is not None else []
        )
        if workflow is not None and not required_nodes and definition.get("workflow_required"):
            missing_workflow_nodes.append("Preset does not declare node requirements; compatibility is unknown")
        stale_models = []
        if workflow is not None:
            for node_id, node in workflow.items():
                if not isinstance(node, dict):
                    continue
                class_type = str(node.get("class_type", ""))
                node_info = object_info.get(class_type) or {}
                input_schemas = (node_info.get("input") or {}) if isinstance(node_info, dict) else {}
                for group in ("required", "optional"):
                    for input_name, schema in (input_schemas.get(group) or {}).items():
                        if not isinstance(schema, (list, tuple)) or not schema:
                            continue
                        choices = schema[0]
                        selected_value = (node.get("inputs") or {}).get(input_name)
                        if (isinstance(choices, (list, tuple)) and choices
                                and isinstance(selected_value, str) and selected_value not in choices):
                            stale_models.append(
                                f"{node_id}.{input_name}: {selected_value} is not in the active server's choices"
                            )
        runnable = bool(
            workflow is not None and not missing_nodes and not missing_workflow_nodes and not stale_models
            and (bool(required_nodes) or not definition.get("workflow_required"))
        )
        report[key] = {
            "label": definition.get("label", key),
            "kind": definition.get("kind", ""),
            "runnable": runnable,
            "workflow_loaded": workflow is not None,
            "missing_nodes": missing_nodes,
            "missing_workflow_nodes": missing_workflow_nodes,
            "stale_models": stale_models,
            "model_requirements": list(definition.get("model_requirements") or []),
            "model_weights_verified": False,
        }
    return report


def validate_quick_tunnel_url(url: str, allow_remote: bool = False) -> str:
    """Accept only HTTPS Cloudflare Quick Tunnel URLs, still subject to the remote opt-in."""
    validated = validate_endpoint(url, allow_remote)
    parsed = urlparse(validated)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not hostname.endswith(".trycloudflare.com"):
        raise ValueError("Enter an HTTPS Cloudflare Quick Tunnel URL ending in .trycloudflare.com.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Enter the tunnel's base URL without a path, query, or fragment.")
    return validated


def cloud_gpu_worker_notebook() -> dict:
    """Return a self-contained Kaggle/Colab notebook; model downloads remain user-controlled."""
    return {
        "cells": [
            {
                "cell_type": "markdown", "metadata": {},
                "source": [
                    "# TubeForge $0 ComfyUI GPU Worker\n",
                    "Run this notebook yourself in Kaggle (which may offer up to 30 GPU hours/week on dual T4s, "
                    "subject to current eligibility and availability) or Google Colab (T4 availability is not "
                    "guaranteed). This boots ComfyUI and a Cloudflare "
                    "Quick Tunnel. It does **not** download checkpoints or install custom model weights. "
                    "Add only models you are licensed to use, and stop the notebook when finished. "
                    "Anyone who learns the temporary tunnel URL may access the exposed ComfyUI API while it runs; "
                    "do not send sensitive media and disable Remote ComfyUI when done. "
                    "Cloud provider quotas, eligibility, and terms can change; TubeForge does not guarantee "
                    "availability or cost."
                ],
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [],
                "source": [
                    "import os, subprocess, sys, time, urllib.request\n",
                    "COMFY_DIR = '/content/ComfyUI' if os.path.isdir('/content') else '/kaggle/working/ComfyUI'\n",
                    "if not os.path.isdir(COMFY_DIR):\n",
                    "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/comfyanonymous/ComfyUI.git', COMFY_DIR], check=True)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', os.path.join(COMFY_DIR, 'requirements.txt')], check=True)\n",
                    "print('ComfyUI installed. Add model files through your own licensed Kaggle dataset / Drive mount; no weights were downloaded.')\n",
                ],
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [],
                "source": [
                    "import os, pathlib, subprocess, time, urllib.request\n",
                    "system = os.uname().machine if hasattr(os, 'uname') else 'x86_64'\n",
                    "asset = 'cloudflared-linux-arm64' if system in ('aarch64', 'arm64') else 'cloudflared-linux-amd64'\n",
                    "cloudflared = '/tmp/cloudflared'\n",
                    "urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/' + asset, cloudflared)\n",
                    "os.chmod(cloudflared, 0o755)\n",
                    "comfy = subprocess.Popen([sys.executable, os.path.join(COMFY_DIR, 'main.py'), '--listen', '0.0.0.0', '--port', '8188'], cwd=COMFY_DIR)\n",
                    "for _ in range(90):\n",
                    "    try:\n",
                    "        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2).read(); break\n",
                    "    except Exception: time.sleep(2)\n",
                    "else: raise RuntimeError('ComfyUI did not start; inspect notebook logs.')\n",
                    "tunnel = subprocess.Popen([cloudflared, 'tunnel', '--url', 'http://127.0.0.1:8188'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "import re, threading\n",
                    "def show_tunnel():\n",
                    "    for line in tunnel.stdout:\n",
                    "        print(line, end='')\n",
                    "        match = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)\n",
                    "        if match: print('Copy this HTTPS URL into TubeForge only after enabling Remote ComfyUI: ' + match.group(0))\n",
                    "threading.Thread(target=show_tunnel, daemon=True).start()\n",
                    "print('Worker running. Keep this notebook session open and stop it when done.')\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def preset_labels(kind: Optional[str] = None) -> Dict[str, str]:
    return {key: value["label"] for key, value in PRESETS.items()
            if kind is None or value["kind"] == kind}
