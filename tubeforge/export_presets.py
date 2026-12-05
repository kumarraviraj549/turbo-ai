"""Local multi-platform export presets, validation, metadata, and FFmpeg packaging."""
import hashlib
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import audio, cache, render

PRESET_FILE = Path(__file__).with_name("export_presets.v1.json")


class SafeZone(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top: float = Field(ge=0, lt=0.5)
    bottom: float = Field(ge=0, lt=0.5)
    side: float = Field(ge=0, lt=0.5)


class ExportPreset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    platform: str = Field(min_length=1)
    aspect_ratio: str = Field(pattern=r"^\d+:\d+$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: int = Field(gt=0, le=120)
    max_duration_seconds: int = Field(gt=0)
    max_file_size_bytes: int = Field(gt=0)
    codec: str = Field(min_length=1)
    video_bitrate: str = Field(pattern=r"^\d+[kKmM]$")
    audio_bitrate: str = Field(pattern=r"^\d+[kKmM]$")
    loudness_lufs: float = Field(ge=-30, le=-5)
    caption_style: str = Field(min_length=1)
    safe_zone: SafeZone
    title_char_limit: int = Field(gt=0)
    description_char_limit: int = Field(gt=0)
    hashtag_limit: int = Field(ge=0)
    last_reviewed: date

    @model_validator(mode="after")
    def ratio_matches_dimensions(self):
        rw, rh = (int(value) for value in self.aspect_ratio.split(":"))
        if abs(self.width / self.height - rw / rh) > 0.01:
            raise ValueError("preset dimensions must match aspect_ratio")
        if self.safe_zone.top + self.safe_zone.bottom >= 1:
            raise ValueError("safe-zone top and bottom margins must leave caption space")
        return self


class PresetCollection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    presets: List[ExportPreset] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [preset.id for preset in self.presets]
        if len(ids) != len(set(ids)):
            raise ValueError("preset ids must be unique")
        return self


def load_presets() -> Dict[str, ExportPreset]:
    data = PresetCollection.model_validate_json(PRESET_FILE.read_text(encoding="utf-8"))
    return {preset.id: preset for preset in data.presets}


def trim_metadata(title: str, description: str, hashtags: Sequence[str],
                  preset: ExportPreset) -> dict:
    clean_tags = []
    if preset.hashtag_limit:
        for raw in hashtags:
            tag = re.sub(r"[^\w]", "", str(raw).lstrip("#"), flags=re.UNICODE)
            if tag and tag.casefold() not in {value.casefold() for value in clean_tags}:
                clean_tags.append(tag)
            if len(clean_tags) >= preset.hashtag_limit:
                break
    title_text = str(title or "").strip()[:preset.title_char_limit].rstrip()
    tag_text = " ".join("#" + tag for tag in clean_tags)
    base_description = str(description or "").strip()
    if tag_text:
        separator = "\n\n" if base_description else ""
        room = max(0, preset.description_char_limit - len(base_description) - len(separator))
        if len(tag_text) <= room:
            base_description += separator + tag_text
        elif not base_description:
            base_description = tag_text[:preset.description_char_limit].rstrip()
    return {"title": title_text, "description": base_description[:preset.description_char_limit].rstrip(),
            "hashtags": clean_tags}


def _probe(path: Path) -> dict:
    command = ["ffprobe", "-v", "error", "-show_entries",
               "format=duration,size:stream=codec_type,width,height", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Could not inspect export input: {result.stderr[-400:]}")
    return json.loads(result.stdout)


def _ratio(value: str) -> Tuple[int, int]:
    width, height = value.split(":")
    return int(width), int(height)


def validate_export(path: Path, preset: ExportPreset,
                    caption_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
                    caption_dimensions: Optional[Tuple[int, int]] = None) -> List[str]:
    """Return advisory warnings for media limits and optional caption rectangles (x1,y1,x2,y2)."""
    path = Path(path)
    if not path.is_file():
        return ["Video file is missing; export validation could not inspect it."]
    info = _probe(path)
    warnings = []
    format_info = info.get("format") or {}
    duration = float(format_info.get("duration") or 0)
    size = int(format_info.get("size") or path.stat().st_size)
    if duration > preset.max_duration_seconds:
        warnings.append(f"Duration {duration:.1f}s exceeds {preset.max_duration_seconds}s.")
    if size > preset.max_file_size_bytes:
        warnings.append(f"File size {size} bytes exceeds {preset.max_file_size_bytes} bytes.")
    stream = next((item for item in info.get("streams", []) if item.get("codec_type") == "video"), None)
    if stream and stream.get("width") and stream.get("height"):
        expected = _ratio(preset.aspect_ratio)
        actual = int(stream["width"]) / int(stream["height"])
        if abs(actual - expected[0] / expected[1]) > 0.01:
            warnings.append(f"Aspect ratio {stream['width']}:{stream['height']} does not match {preset.aspect_ratio}.")
        width, height = caption_dimensions or (int(stream["width"]), int(stream["height"]))
        zone = preset.safe_zone
        for x1, y1, x2, y2 in caption_boxes or []:
            if x1 < width * zone.side or x2 > width * (1 - zone.side) \
                    or y1 < height * zone.top or y2 > height * (1 - zone.bottom):
                warnings.append("One or more captions fall outside the preset safe zone.")
                break
    return warnings


def build_ffmpeg_command(source: Path, destination: Path, preset: ExportPreset,
                         captions_ass: Optional[Path] = None, audio_path: Optional[Path] = None,
                         fit: str = "crop") -> List[str]:
    if fit not in ("crop", "blur"):
        raise ValueError("fit must be 'crop' or 'blur'")
    width, height = preset.width, preset.height
    vf = []
    if fit == "blur":
        graph = ("[0:v]split[fg][bg];[bg]scale={}:{}:force_original_aspect_ratio=increase,"
                 "crop={}:{},gblur=sigma=24[back];[fg]scale={}:{}:force_original_aspect_ratio=decrease"
                 "[front];[back][front]overlay=(W-w)/2:(H-h)/2[composed]".format(
                     width, height, width, height, width, height))
        if captions_ass:
            graph += f";[composed]{render._subtitle_filter(captions_ass)}[outv]"
        else:
            graph += ";[composed]null[outv]"
        vf = [graph]
    else:
        vf = ["scale={}:{}:force_original_aspect_ratio=increase,crop={}:{}".format(
            width, height, width, height)]
        if captions_ass:
            vf.append(render._subtitle_filter(captions_ass))
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(source)]
    if audio_path and Path(audio_path).is_file():
        command.extend(["-i", str(audio_path)])
    if fit == "blur":
        command.extend(["-filter_complex", vf[0], "-map", "[outv]"])
    else:
        command.extend(["-vf", ",".join(vf), "-map", "0:v:0"])
    if audio_path and Path(audio_path).is_file():
        command.extend(["-map", "1:a:0"])
    else:
        command.extend(["-map", "0:a:0?"])
    command.extend(["-r", str(preset.fps), "-c:v", preset.codec, "-b:v", preset.video_bitrate,
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", preset.audio_bitrate])
    if not audio_path or not Path(audio_path).is_file():
        command.extend(["-af", f"loudnorm=I={preset.loudness_lufs}:TP=-1.5:LRA=11"])
    command.extend(["-movflags", "+faststart", str(destination)])
    return command


def export_one(project, preset: ExportPreset, fit: str = "crop",
               should_cancel: Optional[Callable[[], bool]] = None) -> dict:
    outputs = project.data.get("outputs") or {}
    source = Path(outputs.get("video") or "")
    if not source.is_file():
        raise FileNotFoundError("Render the project video before exporting presets.")
    alignment_path = Path(outputs.get("alignment") or "")
    words = json.loads(alignment_path.read_text(encoding="utf-8")) if alignment_path.is_file() else []
    export_root = project.dir / "exports" / preset.id
    export_root.mkdir(parents=True, exist_ok=True)
    target = export_root / f"{project.id}_{preset.id}.mp4"
    source_audio = Path(outputs.get("master_mix") or "")
    audio_path = source_audio if source_audio.is_file() else None
    signature = cache.cache_key(
        _file_sha256(source),
        _file_sha256(audio_path) if audio_path else "",
        preset.model_dump(mode="json"), fit, words,
        project.settings.get("caption_color", "#22D3EE"), render.PIPELINE_VERSION,
    )
    signature_path = target.with_suffix(".sha256")
    if target.is_file() and signature_path.is_file() \
            and signature_path.read_text(encoding="ascii").strip() == signature:
        metadata = _metadata_for_project(project, preset)
        (export_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        warnings = validate_export(target, preset, caption_bounds(preset))
        (export_root / "warnings.json").write_text(json.dumps(warnings, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"video": str(target), "metadata": metadata, "warnings": warnings,
                "cached": True}
    ass_path = None
    if words:
        ass_path = export_root / "captions.ass"
        render.write_kinetic_ass(
            words, ass_path, preset.width, preset.height,
            str(project.settings.get("caption_color", "#22D3EE")), preset.caption_style,
            safe_zone=preset.safe_zone.model_dump(),
        )
    if audio_path:
        normalized_audio = export_root / "preset_audio.wav"
        audio.mix_final(
            None, audio_path, None, normalized_audio, float(outputs.get("duration") or 0),
            voice_vol=0.0, music_vol=1.0, fx_vol=0.0, loudness=preset.loudness_lufs,
        )
        audio_path = normalized_audio
    command = build_ffmpeg_command(source, target, preset, ass_path, audio_path, fit)
    result = render._run_ffmpeg(command, should_cancel)
    if result.returncode:
        raise render.RenderError(f"Preset export failed: {render._ffmpeg_reason(result.stderr)}")
    signature_path.write_text(signature, encoding="ascii")
    metadata = _metadata_for_project(project, preset)
    warnings = validate_export(target, preset, caption_bounds(preset))
    (export_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (export_root / "warnings.json").write_text(json.dumps(warnings, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"video": str(target), "metadata": metadata, "warnings": warnings, "cached": False}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def caption_bounds(preset: ExportPreset) -> List[Tuple[float, float, float, float]]:
    height, width = preset.height, preset.width
    font_size = max(26, int(min(width, height) * (0.055 if height > width else 0.045)))
    bottom = height * (1 - preset.safe_zone.bottom)
    return [(width * preset.safe_zone.side, bottom - font_size * 1.5,
             width * (1 - preset.safe_zone.side), bottom)]


def _metadata_for_project(project, preset: ExportPreset) -> dict:
    plan = project.plan
    outputs = project.data.get("outputs") or {}
    tags = plan.tags if plan else []
    meta = trim_metadata((plan.youtube_title or plan.title) if plan else "TubeForge video",
                         outputs.get("description", ""), tags, preset)
    contains = bool(project.settings.get("youtube_contains_synthetic_media", False))
    meta["contains_realistic_ai_or_altered_content"] = contains
    meta["manual_disclosure_reminder"] = (
        "Review this platform's disclosure controls before publishing; TubeForge does not determine policy compliance."
        if contains and preset.id != "youtube" and preset.id != "youtube-shorts" else ""
    )
    meta["limits_last_reviewed"] = preset.last_reviewed.isoformat()
    return meta


def export_selected(project, preset_ids: Sequence[str], fit: str,
                    should_cancel: Callable[[], bool], progress: Callable[[float, str], None]) -> None:
    presets = load_presets()
    failures = []
    for index, preset_id in enumerate(preset_ids):
        if should_cancel():
            raise render.Cancelled("preset export cancelled")
        if preset_id not in presets:
            raise ValueError(f"Unknown export preset: {preset_id}")
        preset = presets[preset_id]
        project.data.setdefault("exports", {})[preset_id] = {"status": "running", "progress": 0.0}
        project.save()
        try:
            result = export_one(project, preset, fit, should_cancel)
            project.data["exports"][preset_id] = {"status": "done", "progress": 1.0, **result}
        except render.Cancelled:
            project.data["exports"][preset_id] = {"status": "cancelled", "progress": 0.0}
            project.save()
            raise
        except Exception as exc:
            project.data["exports"][preset_id] = {"status": "error", "progress": 0.0, "error": str(exc)[:500]}
            project.save()
            failures.append(f"{preset.platform}: {str(exc)[:240]}")
        project.save()
        progress((index + 1) / max(1, len(preset_ids)), f"Processed {preset.platform} export")
    if failures:
        raise RuntimeError("One or more platform exports failed: " + "; ".join(failures))
