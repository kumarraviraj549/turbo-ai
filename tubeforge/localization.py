"""Linked localized project variants and their translation, voice, timing, and text QA."""
import copy
import json
import math
import shutil
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import cache, config, jobs, llm, render, tts

LOCALIZATION_LANGUAGES = tuple(tts.EDGE_VOICES)
LANGUAGE_CODES = {
    "English": "en", "Hindi": "hi", "Spanish": "es", "French": "fr", "German": "de",
    "Portuguese": "pt", "Italian": "it", "Japanese": "ja", "Korean": "ko", "Chinese": "zh",
    "Arabic": "ar", "Russian": "ru", "Turkish": "tr", "Bengali": "bn", "Tamil": "ta",
    "Indonesian": "id",
}


class LocalizedProjectLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_project_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    target_language: str = Field(min_length=1)
    source_language: str = Field(min_length=1)
    stage: str = "translation_pending"
    glossary: List[str] = Field(default_factory=list)
    translation_draft: Optional[dict] = None
    qa_warnings: List[str] = Field(default_factory=list)
    source_subtitles_included: bool = False

    @field_validator("target_language")
    @classmethod
    def _supported_target_language(cls, value: str) -> str:
        if value not in LOCALIZATION_LANGUAGES:
            raise ValueError(f"Unsupported localization language: {value}")
        return value


def _link_asset(source: str, destination: Path) -> str:
    source_path = Path(source)
    if not source_path.is_file():
        return source
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    try:
        destination.hardlink_to(source_path)
    except OSError:
        shutil.copy2(source_path, destination)
    return str(destination)


def _reuse_visual_state(project: jobs.Project, source: jobs.Project) -> None:
    states = {}
    source_plan = source.plan
    for scene in source_plan.scenes if source_plan else []:
        original = dict(source.state(scene.id))
        target = {}
        for key in (
            "seed", "image_fp", "image_engine", "image_model", "image_warnings", "image_prompt_used",
            "stock_fp", "stock_credit", "stock_page", "stock_provider", "stock_variant",
            "ai_video_fp", "comfyui_fp", "locked_image", "upload", "flow_manual_clip", "hero_clip",
            "variations", "video_references",
        ):
            if key in original:
                target[key] = copy.deepcopy(original[key])
        scene_directory = project.scene_dir(scene.id)
        path_map = {
            "image": "image.jpg", "stock": "stock.mp4", "ai_video": "ai_video.mp4",
            "locked_image": "locked_" + Path(str(original.get("locked_image") or "image")).name,
            "upload": "upload" + Path(str(original.get("upload") or "")).suffix,
            "flow_manual_clip": "flow_manual" + Path(str(original.get("flow_manual_clip") or "")).suffix,
            "hero_clip": "hero_clip" + Path(str(original.get("hero_clip") or "")).suffix,
        }
        for key, filename in path_map.items():
            path = original.get(key)
            if path and Path(path).is_file():
                target[key] = _link_asset(str(path), scene_directory / filename)
        # ComfyUI's cached generated video uses a distinct path from the general AI-video asset.
        comfy_path = original.get("ai_video")
        if original.get("comfyui_fp") and comfy_path and Path(comfy_path).is_file():
            target["ai_video"] = _link_asset(str(comfy_path), scene_directory / "comfyui.mp4")
        states[scene.id] = target
    project.data["scene_state"] = states


def create_localized_project(source_project_id: str, target_language: str,
                             include_source_subtitles: bool = False) -> jobs.Project:
    if target_language not in LOCALIZATION_LANGUAGES:
        raise ValueError(f"Unsupported localization language: {target_language}")
    source = jobs.load_project(source_project_id)
    if not source:
        raise ValueError(f"Source project {source_project_id!r} was not found.")
    if target_language == str(source.settings.get("language") or "English"):
        raise ValueError("Choose a target language different from the source language.")
    outputs = source.data.get("outputs") or {}
    if not outputs.get("video") or not Path(outputs["video"]).is_file():
        raise ValueError("Localization requires a completed source render.")
    if not source.plan or not source.plan.scenes:
        raise ValueError("Localization requires a saved storyboard.")

    data = copy.deepcopy(source.data)
    source_language = str(source.settings.get("language") or "English")
    data["id"] = jobs._new_id((source.plan.title or source.data.get("idea", "film"))[:30] + " " + target_language)
    data["source_project_id"] = source.id
    data["target_language"] = target_language
    data["outputs"] = {}
    data["job"] = {"kind": "", "status": "idle", "progress": 0.0, "stage": ""}
    data["logs"] = []
    for key in ("alignment_word_count", "visual_beats", "beat_mode", "post_render_qa"):
        data.pop(key, None)
    data["localization"] = LocalizedProjectLink(
        source_project_id=source.id, target_language=target_language,
        source_language=source_language,
    ).model_dump(mode="json")
    data["settings"] = {**jobs.DEFAULT_SETTINGS, **source.settings}
    data["settings"].update({
        "language": target_language,
        "voice_engine": "kokoro" if target_language == "English" else
        ("qwen3_tts" if config.secret("QWEN3_TTS_URL") else "edge"),
        "external_voiceover_path": "",
        "character_voices": {},
        "alignment_model": "tiny",
        "youtube_contains_synthetic_media": True,
        "youtube_disclosure_user_set": False,
        "youtube_disclosure_acknowledged": False,
    })
    music_stem = (source.data.get("outputs") or {}).get("music_sfx_stem")
    if music_stem and Path(music_stem).is_file():
        data["settings"]["music_path"] = str(Path(music_stem).resolve())
        data["settings"]["music_mood"] = "none"
        data["settings"]["sfx_on"] = False
        data["settings"]["ambience_on"] = False
        data["settings"]["transition_sfx"] = False
        data["settings"]["local_foley"] = False

    child = jobs.Project(data)
    _reuse_visual_state(child, source)
    if include_source_subtitles:
        source_outputs = source.data.get("outputs") or {}
        target_dir = child.dir / "final"
        target_dir.mkdir(parents=True, exist_ok=True)
        copied = False
        for key in ("srt", "vtt"):
            subtitle = source_outputs.get(key)
            if subtitle and Path(subtitle).is_file():
                destination = target_dir / f"source_{Path(subtitle).name}"
                shutil.copy2(subtitle, destination)
                child.data["outputs"][f"source_{key}"] = str(destination)
                copied = True
        child.data["localization"]["source_subtitles_included"] = copied
    child.save()
    with jobs._OPEN_LOCK:
        jobs._OPEN[child.id] = child
    return child


def estimate_work(project: jobs.Project, route: str = "free") -> dict:
    plan = project.plan
    scenes = plan.scenes if plan else []
    text = [
        value for scene in scenes
        for value in [scene.title, scene.chapter, scene.narration, scene.overlay_text]
        + [line.line for line in scene.dialogue]
    ]
    text.extend([
        plan.title if plan else "", plan.youtube_title if plan else "",
        plan.youtube_description if plan else "", " ".join(plan.tags) if plan else "",
    ])
    chars = sum(len(value or "") for value in text)
    return {
        "scene_translation_calls": len(scenes),
        "metadata_translation_calls": 1,
        "estimated_input_characters": chars,
        "tts_scene_count": sum(bool(scene.narration.strip() or any(d.line.strip() for d in scene.dialogue))
                               for scene in scenes),
        "translation_route": route,
        "estimated_provider_cost_usd": 0.0 if route == "free" else None,
    }


def _call_translation(system: str, payload: dict, route: str, paid_approved: bool,
                      log=None) -> dict:
    if route not in ("free", "automatic"):
        raise ValueError("Translation route must be free or automatic.")
    if route == "automatic" and not paid_approved:
        raise PermissionError("Metered translation requires explicit approval.")
    provider_order = ["openrouter"] if route == "free" else None
    data, provider = llm.complete_json(
        system, json.dumps(payload, ensure_ascii=False), task="fast", max_tokens=3000,
        temperature=0.2, log=log, provider_order=provider_order,
    )
    if log:
        log(f"Machine-translation draft created with {provider}. Review it before synthesis.")
    if not isinstance(data, dict):
        raise ValueError("Translation response must be a JSON object.")
    return data


def translate_project(project: jobs.Project, glossary: Sequence[str], route: str = "free",
                      paid_approved: bool = False, log=None, progress=None, cancelled=None) -> dict:
    if route not in ("free", "automatic"):
        raise ValueError("Translation route must be free or automatic.")
    if route == "automatic" and not paid_approved:
        raise PermissionError("Metered translation requires explicit approval.")
    plan = project.plan
    if not plan:
        raise ValueError("A storyboard is required before translating.")
    language = str(project.data.get("target_language") or "")
    if language not in LOCALIZATION_LANGUAGES:
        raise ValueError(f"Unsupported localization language: {language}")
    glossary_terms = [str(term).strip() for term in glossary if str(term).strip()]
    system = (
        "Translate video script text to the requested language as a draft. Preserve meaning, numbers, scene IDs, "
        "character names, speaker names, bible references, list lengths and JSON structure. Do not translate any "
        "glossary term. Return only JSON matching the requested fields."
    )
    translated_scenes = {}
    total_steps = len(plan.scenes) + 1
    for index, scene in enumerate(plan.scenes):
        if cancelled and cancelled():
            raise jobs.Cancelled()
        payload = {
            "target_language": language, "glossary_do_not_translate": glossary_terms,
            "scene_id": scene.id, "title": scene.title, "chapter": scene.chapter,
            "narration": scene.narration, "overlay_text": scene.overlay_text,
            "dialogue": [{"speaker": line.speaker, "line": line.line} for line in scene.dialogue],
        }
        key = cache.cache_key("localization-scene-v1", route, payload)
        cached = cache.get_json("localization", key)
        if cached and isinstance(cached.get("scene"), dict):
            translated = cached["scene"]
        else:
            response = _call_translation(system, payload, route, paid_approved, log)
            translated = response.get("scene")
            if not isinstance(translated, dict) or translated.get("scene_id") != scene.id:
                raise ValueError(f"Translation response did not preserve scene ID {scene.id}.")
            dialogue = translated.get("dialogue")
            if not isinstance(dialogue, list) or len(dialogue) != len(scene.dialogue):
                raise ValueError(f"Translation response changed dialogue structure in scene {scene.id}.")
            translated["dialogue"] = [
                {"speaker": original.speaker, "line": str(item.get("line") or "")}
                for original, item in zip(scene.dialogue, dialogue)
            ]
            for field in ("title", "chapter", "narration", "overlay_text"):
                if not isinstance(translated.get(field), str):
                    raise ValueError(f"Translation response omitted {field} in scene {scene.id}.")
            cache.put_json("localization", key, {"scene": translated})
        translated_scenes[scene.id] = translated
        if progress:
            progress((index + 1) / max(1, total_steps), f"Translated scene {index + 1}/{len(plan.scenes)}")

    if cancelled and cancelled():
        raise jobs.Cancelled()
    metadata_payload = {
        "target_language": language, "glossary_do_not_translate": glossary_terms,
        "title": plan.title, "youtube_title": plan.youtube_title,
        "youtube_description": plan.youtube_description, "tags": plan.tags,
    }
    key = cache.cache_key("localization-metadata-v1", route, metadata_payload)
    cached = cache.get_json("localization", key)
    if cached and isinstance(cached.get("metadata"), dict):
        metadata = cached["metadata"]
    else:
        response = _call_translation(
            system, {"metadata": metadata_payload}, route, paid_approved, log,
        )
        metadata = response.get("metadata")
        if not isinstance(metadata, dict) or not isinstance(metadata.get("tags"), list):
            raise ValueError("Translation response did not preserve YouTube metadata structure.")
        for field in ("title", "youtube_title", "youtube_description"):
            if not isinstance(metadata.get(field), str):
                raise ValueError(f"Translation response omitted metadata field {field}.")
        metadata["tags"] = [str(item) for item in metadata["tags"]]
        cache.put_json("localization", key, {"metadata": metadata})
    if progress:
        progress(1.0, "Translated metadata")
    return {
        "target_language": language, "scenes": translated_scenes, "metadata": metadata,
        "glossary": glossary_terms, "machine_translation_draft": True,
    }


def translation_task(project: jobs.Project, event, log=None) -> None:
    localization = project.data.get("localization") or {}
    request = localization.get("translation_request") or {}
    if not request:
        raise ValueError("Translation settings are missing; start the localization flow again.")
    def update_progress(value: float, stage: str) -> None:
        with project.lock:
            project.data["job"].update(progress=value, stage=stage)
        project.save(force=False)

    draft = translate_project(
        project, request.get("glossary") or [], str(request.get("route") or "free"),
        bool(request.get("paid_approved")), log or project.log,
        progress=update_progress, cancelled=event.is_set,
    )
    if event.is_set():
        raise jobs.Cancelled()
    localization["translation_draft"] = draft
    localization["stage"] = "translation_review"
    project.data["localization"] = localization
    project.save()


def start_translation_job(project: jobs.Project, glossary: Sequence[str], route: str,
                          paid_approved: bool) -> bool:
    if route == "automatic" and not paid_approved:
        raise PermissionError("Metered translation requires explicit approval.")
    localization = project.data.get("localization") or {}
    localization["translation_request"] = {
        "glossary": [str(item).strip() for item in glossary if str(item).strip()],
        "route": route,
        "paid_approved": bool(paid_approved),
    }
    localization["stage"] = "translation_pending"
    project.data["localization"] = localization
    project.save()
    return jobs.MANAGER.start_task(project, "localization_translation", translation_task)


def approve_translation(project: jobs.Project, draft: dict) -> None:
    if not draft.get("machine_translation_draft"):
        raise ValueError("Only a reviewed machine-translation draft can be approved.")
    plan = project.plan
    if not plan:
        raise ValueError("A storyboard is required before approving translation.")
    translated_scenes = draft.get("scenes") or {}
    for scene in plan.scenes:
        row = translated_scenes.get(scene.id)
        if not isinstance(row, dict):
            raise ValueError(f"Approved draft is missing scene {scene.id}.")
        scene.title, scene.chapter = row["title"], row["chapter"]
        scene.narration, scene.overlay_text = row["narration"], row["overlay_text"]
        dialogue = row.get("dialogue") or []
        if len(dialogue) != len(scene.dialogue):
            raise ValueError(f"Dialogue structure changed for scene {scene.id}.")
        for original, translated in zip(scene.dialogue, dialogue):
            original.line = str(translated["line"])
    metadata = draft["metadata"]
    plan.title = metadata["title"]
    plan.youtube_title = metadata["youtube_title"]
    plan.youtube_description = metadata["youtube_description"]
    plan.tags = metadata["tags"]
    project.set_plan(plan)
    project.data["localization"]["translation_draft"] = draft
    project.data["localization"]["stage"] = "translation_approved"
    project.save()


def _available_font_path(text: str) -> Optional[Path]:
    codepoints = [ord(char) for char in text if char.strip()]
    if any(0x0900 <= code <= 0x097F for code in codepoints):
        candidates = render.DEVANAGARI_FONTS
    elif any(0x3000 <= code <= 0x9FFF for code in codepoints):
        candidates = render.CJK_FONTS + render.UNICODE_FONTS
    elif any(0x0600 <= code <= 0x08FF for code in codepoints):
        candidates = render.UNICODE_FONTS + render.LATIN_FONTS
    else:
        candidates = render.UNICODE_FONTS + render.LATIN_FONTS
    return next((Path(candidate) for candidate in candidates if Path(candidate).is_file()), None)


def font_coverage_warnings(text: str) -> List[str]:
    if not text.strip():
        return []
    path = _available_font_path(text)
    if not path:
        return ["No installed font candidate was found for one or more characters in the localized text."]
    from PIL import ImageFont
    try:
        font = ImageFont.truetype(str(path), 32)
        replacement = font.getmask("\ufffd").tobytes()
        missing = []
        for char in sorted(set(text)):
            if char.isspace() or char.isdigit() or unicodedata.category(char) in ("Mn", "Me", "Cf") \
                    or char in ".,!?;:'\"-()[]{}":
                continue
            mask = font.getmask(char).tobytes()
            if not mask or mask == replacement:
                missing.append(char)
        if missing:
            return [f"Font {path.name} may lack glyphs: " + "".join(missing[:20])]
    except (OSError, ValueError):
        return [f"Could not inspect glyph coverage for font {path.name}."]
    return []


def adjust_timing(project: jobs.Project, aligned_words: Optional[Sequence[dict]] = None) -> List[str]:
    plan = project.plan
    if not plan:
        raise ValueError("A storyboard is required before timing adjustment.")
    required = {}
    scene_ids = {scene.id for scene in plan.scenes}
    aligned_ends = {}
    for word in aligned_words or []:
        scene_id = str(word.get("scene_id") or "")
        if scene_id in scene_ids:
            aligned_ends[scene_id] = max(aligned_ends.get(scene_id, 0.0), float(word.get("end") or 0.0))
    for scene in plan.scenes:
        parts = project.state(scene.id).get("voice_parts") or []
        speech_end = max((float(part.get("offset") or 0) + float(part.get("duration") or 0)
                          for part in parts), default=0.0)
        speech_end = max(speech_end, aligned_ends.get(scene.id, 0.0))
        required[scene.id] = speech_end + jobs.LEAD_IN + jobs.TAIL if parts else 0.0
        if aligned_ends.get(scene.id):
            required[scene.id] = max(required[scene.id], aligned_ends[scene.id] + jobs.TAIL)
    target = max(sum(max(0.1, scene.duration) for scene in plan.scenes), sum(required.values()))
    jobs.auto_scale_scene_durations(plan, target)
    warnings = []
    for scene in plan.scenes:
        needed = required[scene.id]
        if needed > 30.0:
            warnings.append(f"{scene.title}: narration needs {needed:.1f}s, beyond the 30s scene limit.")
        elif needed > scene.duration:
            scene.duration = min(30.0, math.ceil(needed * 10) / 10)
        elif needed and scene.duration - needed >= 4.0:
            warnings.append(f"{scene.title}: about {scene.duration - needed:.1f}s of scene time may be silence.")
    project.set_plan(plan)
    project.data["localization"]["qa_warnings"] = warnings
    project.save()
    return warnings


def generate_localized_audio(project: jobs.Project, event, log=None) -> None:
    localization = project.data.get("localization") or {}
    if localization.get("stage") != "translation_approved":
        raise ValueError("Approve the translation before generating any speech.")
    engine = str(project.settings.get("voice_engine") or "")
    if engine in ("sarvam", "groq_orpheus", "cf_aura2") and not localization.get("paid_generation_approved"):
        raise PermissionError(f"{engine} may use a metered provider; approve it before generating speech.")
    if engine in ("edge", "edge_tts") and not localization.get("edge_draft_approved"):
        raise PermissionError("Edge TTS is an online draft engine; approve draft synthesis before using it.")
    if engine == "chatterbox":
        raise ValueError("Voice cloning engines are not supported in project localization.")
    plan = project.plan
    if not plan:
        raise ValueError("A storyboard is required before generating speech.")
    for index, scene in enumerate(plan.scenes):
        if event.is_set():
            raise jobs.Cancelled()
        jobs.ensure_voice(project, scene, log or project.log)
        with project.lock:
            project.data["job"].update(
                progress=(index + 1) / max(1, len(plan.scenes)),
                stage=f"Localized narration {index + 1}/{len(plan.scenes)}",
            )
        project.save()
    words = jobs._align_project_voice(project)
    if not words:
        raise RuntimeError("Word alignment returned no words; check TTS and local faster-whisper availability.")
    before_adjustment = [scene.duration for scene in plan.scenes]
    timing_warnings = adjust_timing(project, words)
    if event.is_set():
        raise jobs.Cancelled()
    adjusted_plan = project.plan
    if adjusted_plan and [scene.duration for scene in adjusted_plan.scenes] != before_adjustment:
        words = jobs._align_project_voice(project)
        if not words:
            raise RuntimeError("Word alignment returned no words after timing adjustment.")
    chunks = render.chunk_words(
        [{"start": item["start"], "end": item["end"], "text": item["word"]} for item in words],
        int(project.settings.get("caption_words") or 7),
    )
    final_dir = project.dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    code = LANGUAGE_CODES[str(localization["target_language"])]
    srt = render.write_srt(chunks, final_dir / f"subtitles_{code}.srt")
    vtt = render.write_vtt(chunks, final_dir / f"subtitles_{code}.vtt")
    plan = project.plan
    texts = []
    if plan:
        texts.extend(value for scene in plan.scenes for value in (
            scene.title, scene.chapter, scene.narration, scene.overlay_text,
            *(dialogue.line for dialogue in scene.dialogue),
        ))
        texts.extend([plan.title, plan.youtube_title, plan.youtube_description, *plan.tags])
    warnings = list(timing_warnings)
    if str(localization["target_language"]) == "Arabic" and not render.pillow_raqm_available():
        warnings.append("Arabic right-to-left shaping may be incomplete in burned text; review the exported subtitles.")
    for text in texts:
        warnings.extend(font_coverage_warnings(text))
    localization["stage"] = "audio_ready"
    localization["qa_warnings"] = list(dict.fromkeys(warnings))
    localization["alignment"] = str(project.dir / "alignment.json")
    localization["srt"] = str(srt)
    localization["vtt"] = str(vtt)
    project.data["localization"] = localization
    project.save()
