"""Structured AI Director actions and metadata-based continuity checks."""
from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import llm, planner


DIRECTOR_ACTION_TYPES = {
    "create_shot",
    "modify_shot",
    "generate_image",
    "generate_video",
    "change_camera",
    "change_lighting",
    "modify_atmosphere",
    "replace_clip",
    "create_alternatives",
    "review_visual_continuity",
    "suggest_transition",
    "improve_pacing",
    "sound_design",
}

_ACTION_FIELDS = {
    "create_shot": {
        "title", "purpose", "subject", "action", "mood", "image_prompt", "video_prompt",
        "negative_prompt", "camera_move", "camera_angle", "camera_position", "shot_type",
        "lens", "depth_of_field", "lighting", "atmosphere", "background_activity",
        "movement_direction", "opening_frame", "ending_frame", "duration", "characters",
        "environment", "objects", "music_cue", "sfx", "ambience", "transition",
    },
    "modify_shot": {
        "purpose", "subject", "action", "mood", "image_prompt", "video_prompt", "negative_prompt",
        "camera_move", "camera_angle", "camera_position", "shot_type", "lens", "depth_of_field",
        "lighting", "atmosphere", "background_activity", "movement_direction", "opening_frame",
        "ending_frame", "duration", "characters", "environment", "objects", "music_cue",
        "sfx", "ambience", "transition",
    },
    "generate_image": {"image_prompt", "negative_prompt"},
    "generate_video": {"video_prompt", "negative_prompt"},
    "change_camera": {"camera_move", "camera_angle", "camera_position", "shot_type", "lens"},
    "change_lighting": {"lighting", "color_grade"},
    "modify_atmosphere": {"atmosphere", "background_activity", "movement_direction"},
    "replace_clip": {"version_id"},
    "create_alternatives": {"alternatives"},
    "review_visual_continuity": set(),
    "suggest_transition": {"transition"},
    "improve_pacing": {"duration", "music_cue", "transition"},
    "sound_design": {"music_cue", "sfx", "ambience"},
}


def existing_scene_clip(scene: planner.Scene, state: dict) -> str:
    return next(
        (str(path) for path in (scene.hero_clip, state.get("clip", "")) if path and Path(path).is_file()),
        "",
    )


class DirectorAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    type: str
    scene_id: str
    title: str = Field(min_length=1, max_length=160)
    rationale: str = Field(default="", max_length=800)
    updates: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def valid_type(cls, value: str) -> str:
        if value not in DIRECTOR_ACTION_TYPES:
            raise ValueError(f"Unsupported Director action: {value}")
        return value

    @field_validator("scene_id")
    @classmethod
    def valid_scene_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Director actions must identify a storyboard scene.")
        return value


def _scene_summary(scene: planner.Scene, state: dict) -> dict:
    versions = state.get("video_versions") or []
    approved = [
        {"id": item.get("id"), "mode": item.get("mode"), "prompt": item.get("prompt", "")[:400],
         "status": item.get("status"), "exists": Path(str(item.get("path") or "")).is_file()}
        for item in versions[-6:] if item.get("approved")
    ]
    return {
        "id": scene.id, "title": scene.title, "purpose": scene.purpose, "act": scene.act,
        "chapter": scene.chapter, "narration": scene.narration[:500],
        "dialogue": [line.model_dump() for line in scene.dialogue],
        "characters": scene.characters, "environment": scene.environment, "objects": scene.objects,
        "shot_type": scene.shot_type, "camera_move": scene.camera_move,
        "camera_angle": scene.camera_angle, "lighting": scene.lighting,
        "atmosphere": scene.atmosphere, "duration": scene.duration,
        "image_prompt": scene.image_prompt[:500], "video_prompt": scene.video_prompt[:500],
        "music_cue": scene.music_cue, "sfx": scene.sfx, "ambience": scene.ambience,
        "approved_clip": bool(scene.hero_clip and Path(scene.hero_clip).is_file()),
        "approved_versions": approved,
    }


def director_context(project, target_scene_id: str) -> dict:
    plan = project.plan
    if plan is None:
        raise ValueError("Generate a storyboard before asking the AI Director.")
    target_index = next((i for i, scene in enumerate(plan.scenes) if scene.id == target_scene_id), None)
    if target_index is None:
        raise ValueError("The selected Director scene is no longer in the storyboard.")
    bible = project.data.get("visualBible") or {}
    states = project.data.get("scene_state") or {}
    return {
        "story": {
            "title": plan.title, "genre": plan.genre, "logline": plan.logline,
            "hook": plan.hook, "storyline": plan.storyline, "ending": plan.ending,
            "visual_identity": plan.visual_identity, "music_mood": plan.music_mood,
        },
        "characters": [item.model_dump(mode="json") for item in plan.characters],
        "environments": [item.model_dump(mode="json") for item in plan.environments],
        "objects": [item.model_dump(mode="json") for item in plan.objects],
        "visual_bible": {
            "approved": bool(bible.get("approved")), "style_prefix": bible.get("stylePrefix", ""),
            "characters": [
                {"id": item.get("id"), "name": item.get("name"),
                 "description": item.get("description"),
                 "reference_available": bool(item.get("referenceImagePath")
                                             and Path(item["referenceImagePath"]).is_file())}
                for item in bible.get("characters", []) if isinstance(item, dict)
            ],
        },
        "scenes": [_scene_summary(scene, states.get(scene.id) or {}) for scene in plan.scenes],
        "selected_scene_id": target_scene_id,
        "neighboring_scenes": [
            _scene_summary(plan.scenes[index], states.get(plan.scenes[index].id) or {})
            for index in (target_index - 1, target_index, target_index + 1)
            if 0 <= index < len(plan.scenes)
        ],
        "project_audio": {
            "music_source": project.settings.get("music_source", ""),
            "voice_engine": project.settings.get("voice_engine", ""),
            "fps": project.settings.get("fps", 30),
            "aspect": project.settings.get("aspect", "16:9"),
        },
    }


def _validate_actions(payload: Any, project, target_scene_id: str) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("actions"), list):
        raise ValueError("The Director response must contain an actions array.")
    if not 1 <= len(payload["actions"]) <= 8:
        raise ValueError("The Director must return between one and eight reviewable actions.")
    scene_ids = {scene.id for scene in (project.plan.scenes if project.plan else [])}
    actions = []
    for raw in payload["actions"]:
        action = DirectorAction.model_validate(raw)
        if action.scene_id not in scene_ids:
            raise ValueError(f"Director action targets unknown scene {action.scene_id!r}.")
        allowed = _ACTION_FIELDS[action.type]
        unsupported = set(action.updates) - allowed
        if unsupported:
            raise ValueError(
                f"{action.type} action contains unsupported updates: {', '.join(sorted(unsupported))}."
            )
        if action.type == "create_alternatives":
            alternatives = action.updates.get("alternatives")
            if not isinstance(alternatives, list) or not 2 <= len(alternatives) <= 3:
                raise ValueError("Alternative treatments must contain two or three options.")
            if any(not isinstance(item, dict) or not str(item.get("video_prompt", "")).strip()
                   for item in alternatives):
                raise ValueError("Every alternative must include a video_prompt.")
        if action.type == "replace_clip" and not action.updates.get("version_id"):
            raise ValueError("A replace-clip action must identify an existing candidate version.")
        actions.append(action.model_dump(mode="json"))
    return {"actions": actions, "selected_scene_id": target_scene_id}


def _validate_scene_entities(scene: planner.Scene, plan: planner.CinematicPlan) -> None:
    known_characters = {item.name.casefold() for item in plan.characters if item.name}
    missing_characters = [name for name in scene.characters if name.casefold() not in known_characters]
    if missing_characters:
        raise ValueError("Director actions cannot assign unknown characters: " + ", ".join(missing_characters))
    if scene.environment and scene.environment.casefold() not in {
        item.name.casefold() for item in plan.environments if item.name
    }:
        raise ValueError("Director actions cannot assign an unknown environment.")
    known_objects = {item.name.casefold() for item in plan.objects if item.name}
    missing_objects = [name for name in scene.objects if name.casefold() not in known_objects]
    if missing_objects:
        raise ValueError("Director actions cannot assign unknown props: " + ", ".join(missing_objects))


def propose_actions(project, instruction: str, target_scene_id: str, log=None) -> dict:
    """Ask the configured text-model router for bounded, reviewable storyboard actions."""
    instruction = str(instruction or "").strip()
    if not instruction:
        raise ValueError("Enter a direction for the AI Film Director.")
    if len(instruction) > 2000:
        raise ValueError("Director instructions must be 2,000 characters or fewer.")
    context = director_context(project, target_scene_id)
    system = (
        "You are TubeForge's film director. Return strict JSON with an actions array containing 1-8 "
        "structured proposals. Do not execute actions, change the storyline, invent asset paths or claim "
        "that references guarantee identity. Use only action types: " + ", ".join(sorted(DIRECTOR_ACTION_TYPES)) +
        ". Each action must have type, scene_id, title, rationale, and updates. Only use fields valid for that "
        "action type. Keep updates limited to safe storyboard fields. For generation actions, only prepare a prompt; "
        "the user will separately start generation. For replace_clip, use only a version ID present in context. "
        "Use scene IDs exactly as supplied."
    )
    prompt = (
        "PROJECT CONTEXT (JSON):\n" + json.dumps(context, ensure_ascii=False, default=str)[:26000] +
        "\n\nSELECTED SCENE: " + target_scene_id +
        "\n\nDIRECTOR INSTRUCTION:\n" + instruction +
        "\n\nAllowed fields by action:\n" +
        json.dumps({key: sorted(value) for key, value in _ACTION_FIELDS.items()}, ensure_ascii=False)
    )
    result, model = llm.complete_json(
        system, prompt, task="creative", max_tokens=2600, temperature=0.35,
        validate=lambda data: _validate_actions(data, project, target_scene_id),
        log=log, use_cache=False,
    )
    director_state = project.data.setdefault("film_director", {})
    proposal = {
        "id": uuid.uuid4().hex[:12], "instruction": instruction, "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "pending", **result,
    }
    director_state["latest_proposal"] = proposal
    director_state.setdefault("history", []).append({
        key: proposal[key] for key in ("id", "instruction", "model", "created_at", "status")
    })
    director_state["history"] = director_state["history"][-30:]
    project.save()
    return proposal


def analyze_continuity(project) -> dict:
    """Metadata-only continuity warnings; this does not inspect faces or claim visual certainty."""
    plan = project.plan
    if plan is None:
        raise ValueError("Generate a storyboard before reviewing continuity.")
    bible = project.data.get("visualBible") or {}
    char_refs = {
        str(key).casefold(): value for key, value in
        (project.settings.get("char_refs") or {}).items() if value
    }
    visual_characters = {
        str(item.get("name", "")).casefold(): item
        for item in bible.get("characters", []) if isinstance(item, dict)
    }
    character_names = {item.name.casefold() for item in plan.characters if item.name}
    environment_names = {item.name.casefold() for item in plan.environments if item.name}
    object_names = {item.name.casefold() for item in plan.objects if item.name}
    appearance_count: Dict[str, int] = {}
    environment_count: Dict[str, int] = {}
    object_count: Dict[str, int] = {}
    for scene in plan.scenes:
        for name in scene.characters:
            appearance_count[name.casefold()] = appearance_count.get(name.casefold(), 0) + 1
        if scene.environment:
            environment_count[scene.environment.casefold()] = (
                environment_count.get(scene.environment.casefold(), 0) + 1
            )
        for name in scene.objects:
            object_count[name.casefold()] = object_count.get(name.casefold(), 0) + 1

    findings = []

    def add(scene, kind, message, suggestion, confidence):
        findings.append({
            "scene_id": scene.id if scene else "",
            "scene": scene.title if scene else "Project",
            "kind": kind, "message": message, "suggestion": suggestion,
            "confidence": round(confidence, 2),
        })

    for index, scene in enumerate(plan.scenes):
        for name in scene.characters:
            key = name.casefold()
            if key not in character_names:
                add(scene, "unknown_character", f"{name!r} is referenced but missing from the Character Bible.",
                    "Add the character to Story before generating this shot.", 0.96)
            elif appearance_count.get(key, 0) > 1:
                entry = visual_characters.get(key, {})
                ref = entry.get("referenceImagePath") or char_refs.get(key)
                if not ref or not Path(ref).is_file():
                    ref = next((value for name, value in char_refs.items()
                                if name == key and Path(value).is_file()), "")
                if not ref or not Path(ref).is_file():
                    add(scene, "missing_character_reference",
                        f"Recurring character {name!r} has no available approved reference image.",
                        "Add and review a character reference; image models can still drift.", 0.9)
        if scene.environment and scene.environment.casefold() not in environment_names:
            add(scene, "unknown_environment",
                f"Location {scene.environment!r} is not defined in the Environment Bible.",
                "Create a location entry with architecture, layout and visual anchors.", 0.94)
        elif scene.environment:
            environment = next(item for item in plan.environments
                               if item.name.casefold() == scene.environment.casefold())
            valid_refs = [path for path in environment.reference_images if path and Path(path).is_file()]
            if environment_count.get(scene.environment.casefold(), 0) > 1 and not valid_refs:
                add(scene, "missing_environment_reference",
                    f"Recurring location {scene.environment!r} has no available reference image.",
                    "Add a location reference or confirm continuity manually.", 0.72)
        for name in scene.objects:
            if name.casefold() not in object_names:
                add(scene, "unknown_object", f"Prop {name!r} is not defined in the Object Bible.",
                    "Add a stable prop description and reference image if available.", 0.94)
            elif object_count.get(name.casefold(), 0) > 1:
                item = next(value for value in plan.objects if value.name.casefold() == name.casefold())
                if not any(path and Path(path).is_file() for path in item.reference_images):
                    add(scene, "missing_object_reference",
                        f"Recurring prop {name!r} has no available reference image.",
                        "Add a prop reference or confirm its visual consistency manually.", 0.68)
        speakers = {item.name.casefold() for item in plan.characters if item.name}
        for line in scene.dialogue:
            if line.speaker and line.speaker.casefold() not in speakers:
                add(scene, "unknown_speaker", f"Dialogue speaker {line.speaker!r} is not in the Character Bible.",
                    "Match the speaker to a character or add the missing character.", 0.92)
        if index >= 2:
            previous = plan.scenes[index - 1]
            prior = plan.scenes[index - 2]
            if scene.shot_type == previous.shot_type == prior.shot_type:
                add(scene, "repeated_shot_size",
                    f"Three consecutive scenes use {scene.shot_type!r}.",
                    "Vary shot scale only if it supports the story beat.", 0.65)
            if scene.camera_move == previous.camera_move == prior.camera_move:
                add(scene, "repeated_camera_move",
                    f"Three consecutive scenes use {scene.camera_move!r}.",
                    "Consider a motivated camera change or keep the repetition as an intentional motif.", 0.62)
            if scene.transition == previous.transition == prior.transition:
                add(scene, "repeated_transition",
                    f"Three consecutive scene transitions use {scene.transition!r}.",
                    "Vary transitions when the story beat or action motivates a change.", 0.6)
        state = (project.data.get("scene_state") or {}).get(scene.id) or {}
        has_clip_path = bool(scene.hero_clip or state.get("clip"))
        if has_clip_path and not existing_scene_clip(scene, state):
            add(scene, "missing_approved_clip", "The active scene clip path is missing.",
                "Restore a prior version or import/approve a replacement clip.", 0.98)

    for environment in plan.environments:
        for path in environment.reference_images:
            if path and not Path(path).is_file():
                add(None, "missing_environment_reference",
                    f"Environment {environment.name!r} has a missing reference image.",
                    "Re-upload the location reference before generating new scenes.", 0.98)
    for item in plan.objects:
        for path in item.reference_images:
            if path and not Path(path).is_file():
                add(None, "missing_object_reference",
                    f"Object {item.name!r} has a missing reference image.",
                    "Re-upload the prop reference before generating new scenes.", 0.98)
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "storyboard metadata; no face recognition or semantic video model was run",
        "confidence": 0.65 if findings else 0.55,
        "findings": findings,
        "status": "review" if findings else "no_metadata_warnings",
    }
    return report


def scene_reference_paths(project, scene: planner.Scene) -> dict:
    """Return available image references by semantic role for compatible providers."""
    plan = project.plan
    if plan is None:
        return {}
    references = {}
    bible = project.data.get("visualBible") or {}
    char_refs = project.settings.get("char_refs") or {}
    characters = {item.name.casefold(): item for item in plan.characters}
    visual_characters = {
        str(item.get("name", "")).casefold(): item
        for item in bible.get("characters", []) if isinstance(item, dict)
    }
    for name in scene.characters:
        item = characters.get(name.casefold())
        record = visual_characters.get(name.casefold(), {})
        path = record.get("referenceImagePath") or char_refs.get(name)
        if item and (not path or not Path(path).is_file()):
            path = next((value for key, value in char_refs.items()
                         if str(key).casefold() == name.casefold() and Path(value).is_file()), "")
        if path and Path(path).is_file():
            references.setdefault("character", []).append(Path(path))
    environment = next((item for item in plan.environments
                        if item.name.casefold() == scene.environment.casefold()), None)
    if environment:
        references["environment"] = [Path(path) for path in environment.reference_images
                                     if path and Path(path).is_file()]
    objects = {item.name.casefold(): item for item in plan.objects}
    references["object"] = [
        Path(path) for name in scene.objects if name.casefold() in objects
        for path in objects[name.casefold()].reference_images if path and Path(path).is_file()
    ]
    return references


def use_previous_scene_final_frame(project, scene_id: str) -> Path:
    """Extract the preceding approved/rendered clip's final frame as an explicit next-shot reference."""
    plan = project.plan
    if plan is None:
        raise ValueError("Generate a storyboard before preparing a continuity frame.")
    index = next((i for i, scene in enumerate(plan.scenes) if scene.id == scene_id), None)
    if index is None or index == 0:
        raise ValueError("The selected scene has no preceding scene.")
    previous = plan.scenes[index - 1]
    state = (project.data.get("scene_state") or {}).get(previous.id) or {}
    source = existing_scene_clip(previous, state)
    if not source:
        raise FileNotFoundError("The preceding scene has no available approved or rendered video clip.")
    stat = Path(source).stat()
    signature = hashlib.sha256(
        f"{previous.id}:{source}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    target = project.scene_dir(scene_id) / "continuity_references" / f"{signature}_last_frame.png"
    if not target.is_file():
        from . import jobs
        jobs.extract_hero_last_frame(Path(source), target)
    project.state(scene_id)["continuity_first_frame"] = str(target)
    project.state(scene_id)["continuity_source_scene_id"] = previous.id
    project.save()
    return target


def apply_actions(project, proposal_id: str, selected_action_ids: List[str]) -> dict:
    """Apply only user-selected, allowlisted storyboard edits; generation remains separately explicit."""
    state = project.data.get("film_director") or {}
    source_proposal = state.get("latest_proposal") or {}
    proposal = source_proposal
    if proposal.get("id") != proposal_id:
        raise ValueError("This Director proposal is no longer current.")
    available_actions = proposal.get("actions", [])
    action_ids = {item.get("id") for item in available_actions}
    selected = set(selected_action_ids)
    if selected - action_ids:
        raise ValueError("One or more selected Director actions are no longer available.")
    actions = [item for item in available_actions if item.get("id") in selected]
    if not actions:
        raise ValueError("Select at least one Director action to approve.")
    if any(item.get("status") == "approved" for item in actions):
        raise ValueError("This Director action has already been approved.")
    plan = project.plan
    if plan is None:
        raise ValueError("Generate a storyboard before applying Director actions.")
    index_by_id = {scene.id: index for index, scene in enumerate(plan.scenes)}
    applied = []
    replacements = []
    director_state = copy.deepcopy(state)
    proposal = director_state.get("latest_proposal") or {}
    for raw in actions:
        action = DirectorAction.model_validate(raw)
        if action.scene_id not in index_by_id:
            raise ValueError(f"Director action targets missing scene {action.scene_id!r}.")
        scene_index = index_by_id[action.scene_id]
        scene = plan.scenes[scene_index]
        updates = dict(action.updates)
        unsupported = set(updates) - _ACTION_FIELDS[action.type]
        if unsupported:
            raise ValueError(f"Director action contains unsupported updates: {', '.join(sorted(unsupported))}.")
        if action.type == "review_visual_continuity":
            director_state["continuity_report"] = analyze_continuity(project)
        elif action.type == "replace_clip":
            version = next(
                (item for item in project.state(action.scene_id).get("video_versions", [])
                 if item.get("id") == str(updates["version_id"])),
                None,
            )
            if not version or version.get("status") == "rejected" or not Path(version.get("path", "")).is_file():
                raise ValueError("The replacement clip must be an existing, non-rejected candidate.")
            replacements.append((action.scene_id, str(updates["version_id"])))
        elif action.type == "create_alternatives":
            director_state.setdefault("alternatives", {})[action.scene_id] = [
                {"id": uuid.uuid4().hex[:10], **item} for item in updates["alternatives"]
            ]
        elif action.type == "create_shot":
            if len(plan.scenes) >= planner.MAX_SCENES:
                raise ValueError(f"The storyboard is limited to {planner.MAX_SCENES} scenes.")
            base = scene.model_dump(by_alias=True)
            base.update({
                "id": uuid.uuid4().hex[:8],
                "title": f"Insert · {scene.title}"[:160],
                "narration": "", "dialogue": [], "duration": min(6.0, max(2.0, scene.duration)),
                "hero_clip": "", "source": "original_motion",
            })
            base.update(updates)
            new_scene = planner.Scene.model_validate(base).normalise(
                project.settings.get("style", "Hollywood Blockbuster"),
                float(project.settings.get("scene_duration", 6.0)),
            )
            _validate_scene_entities(new_scene, plan)
            plan.scenes.insert(scene_index + 1, new_scene)
            index_by_id = {item.id: i for i, item in enumerate(plan.scenes)}
        elif action.type in {
            "modify_shot", "generate_image", "generate_video", "change_camera", "change_lighting",
            "modify_atmosphere", "suggest_transition", "improve_pacing", "sound_design",
        }:
            if action.type in {"generate_image", "generate_video"}:
                prompt_key = "image_prompt" if action.type == "generate_image" else "video_prompt"
                if not updates.get(prompt_key):
                    raise ValueError(f"{action.type} action must include {prompt_key}.")
            values = {**scene.model_dump(by_alias=True), **updates}
            values["id"] = scene.id
            candidate = planner.Scene.model_validate(values).normalise(
                project.settings.get("style", "Hollywood Blockbuster"),
                float(project.settings.get("scene_duration", 6.0)),
            )
            _validate_scene_entities(candidate, plan)
            plan.scenes[scene_index] = candidate
        applied.append(action.id)
    for action in proposal.get("actions", []):
        if action.get("id") in applied:
            action["status"] = "approved"
    proposal["status"] = "partially_approved" if len(applied) < len(proposal.get("actions", [])) else "approved"
    project.data["film_director"] = director_state
    project.set_plan(plan)
    project.save()
    if replacements:
        from . import jobs
        for scene_id, version_id in replacements:
            jobs.approve_video_version(project, scene_id, version_id)
    return {"applied": len(applied), "action_ids": applied}


def apply_alternative_prompt(project, scene_id: str, alternative_id: str) -> None:
    alternatives = ((project.data.get("film_director") or {}).get("alternatives") or {}).get(scene_id, [])
    alternative = next((item for item in alternatives if item.get("id") == alternative_id), None)
    if not alternative:
        raise ValueError("The selected alternative treatment is no longer available.")
    plan = project.plan
    scene = next((item for item in plan.scenes if item.id == scene_id), None) if plan else None
    if scene is None:
        raise ValueError("The selected scene is no longer in the storyboard.")
    scene.video_prompt = str(alternative["video_prompt"])
    if alternative.get("image_prompt"):
        scene.image_prompt = str(alternative["image_prompt"])
    project.set_plan(plan)
    project.save()
