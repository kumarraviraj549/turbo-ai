"""AI story & production planner.
Stage A (creative model): treatment - title, logline, hook, storyline, character bible, environments, visual identity,
music direction, ending, YouTube metadata and one beat per scene.
Stage B (fast models, parallel batches spread across providers): full cinematic scene breakdowns.
Also: Auto Cinematic Mode (AI picks settings), script import, prompt enhancement, single-scene regeneration."""
import concurrent.futures as cf
import hashlib
import json
import math
import re
import uuid
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import cinema, llm

WORDS_PER_SEC = 2.35
MAX_SCENES = 250


def _s(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return ", ".join(_s(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_s(x)}" for k, x in v.items())
    return str(v).strip()


class Character(BaseModel):
    id: str = ""
    name: str = ""
    role: str = ""
    look: str = Field("", description="consistent visual description: age, face, hair, clothing, palette")
    personality: str = ""
    voice: str = Field("", description="male/female/child/robotic + tone")
    age_range: str = ""
    face: str = ""
    hair: str = ""
    eye_colour: str = ""
    body_proportions: str = ""
    clothing: str = ""
    accessories: str = ""
    distinctive_features: str = ""
    approved_video_references: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _stable_id(cls, values):
        if isinstance(values, dict):
            values = dict(values)
            if not values.get("id"):
                name = _s(values.get("name")).casefold()
                values["id"] = hashlib.sha256(
                    f"character:{name}".encode("utf-8")
                ).hexdigest()[:16] if name else uuid.uuid4().hex[:16]
        return values

    @field_validator("name", "role", "look", "personality", "voice", "age_range", "face", "hair",
                     "eye_colour", "body_proportions", "clothing", "accessories", "distinctive_features",
                     mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)

    def visual_description(self) -> str:
        details = [
            f"age {self.age_range}" if self.age_range else "",
            self.face, f"{self.hair} hair" if self.hair else "",
            f"{self.eye_colour} eyes" if self.eye_colour else "",
            self.body_proportions, f"clothing: {self.clothing}" if self.clothing else "",
            f"accessories: {self.accessories}" if self.accessories else "",
            self.distinctive_features,
        ]
        return "; ".join(value for value in [self.look, *details] if value)


class Environment(BaseModel):
    id: str = ""
    name: str = ""
    look: str = ""
    architecture: str = ""
    layout: str = ""
    palette: str = ""
    weather: str = ""
    time_of_day: str = ""
    lighting: str = ""
    background_elements: List[str] = Field(default_factory=list)
    props: List[str] = Field(default_factory=list)
    reference_images: List[str] = Field(default_factory=list)
    approved_scene_references: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _stable_id(cls, values):
        if isinstance(values, dict):
            values = dict(values)
            if not values.get("id"):
                name = _s(values.get("name")).casefold()
                values["id"] = hashlib.sha256(
                    f"environment:{name}".encode("utf-8")
                ).hexdigest()[:16] if name else uuid.uuid4().hex[:16]
        return values

    @field_validator("background_elements", "props", "reference_images", "approved_scene_references",
                     mode="before")
    @classmethod
    def _text_lists(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, dict):
            return [_s(value)]
        try:
            values = list(value)
        except TypeError:
            values = [value]
        return [_s(item) for item in values if _s(item)]

    @field_validator("name", "look", "architecture", "layout", "palette", "weather", "time_of_day", "lighting",
                     mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)

    def visual_description(self) -> str:
        details = [
            f"architecture: {self.architecture}" if self.architecture else "",
            f"layout: {self.layout}" if self.layout else "",
            f"palette: {self.palette}" if self.palette else "",
            f"weather: {self.weather}" if self.weather else "",
            f"time: {self.time_of_day}" if self.time_of_day else "",
            f"lighting: {self.lighting}" if self.lighting else "",
            f"background: {', '.join(self.background_elements)}" if self.background_elements else "",
            f"props: {', '.join(self.props)}" if self.props else "",
        ]
        return "; ".join(value for value in [self.look, *details] if value)


class StoryObject(BaseModel):
    id: str = ""
    name: str = ""
    description: str = ""
    reference_images: List[str] = Field(default_factory=list)
    approved_video_references: List[str] = Field(default_factory=list)
    scenes: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _stable_id(cls, values):
        if isinstance(values, dict):
            values = dict(values)
            if not values.get("id"):
                name = _s(values.get("name")).casefold()
                values["id"] = hashlib.sha256(
                    f"object:{name}".encode("utf-8")
                ).hexdigest()[:16] if name else uuid.uuid4().hex[:16]
        return values

    @field_validator("name", "description", mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)

    def visual_description(self) -> str:
        return self.description


class DialogueLine(BaseModel):
    speaker: str = ""
    line: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)


class Scene(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    title: str = ""
    act: str = ""
    chapter: str = "Chapter 1"
    purpose: str = ""
    narration: str = ""
    screenplay_heading: str = ""
    subtext: str = ""
    dramatic_pause_sec: float = 0.0
    continuity_mode: str = "jump_to"
    eyeline_direction: str = "center"
    world_state_tags: List[str] = Field(default_factory=list)
    world_state_clears: List[str] = Field(default_factory=list)
    shot_tier: int = 0
    is_hero_scene: bool = False
    hero_clip: str = ""
    dialogue: List[DialogueLine] = Field(default_factory=list)
    emotion: str = ""
    lens: str = Field(default="", description="lens or focal length, e.g. 35mm anamorphic")
    subject: str = ""
    action: str = ""
    mood: str = ""
    image_prompt: str = ""
    video_prompt: str = ""
    negative_prompt: str = ""
    camera_move: str = "Slow dolly in"
    camera_angle: str = "Eye level"
    shot_type: str = "Wide establishing"
    camera_position: str = ""
    depth_of_field: str = ""
    background_activity: str = ""
    movement_direction: str = ""
    opening_frame: str = ""
    ending_frame: str = ""
    generation_method: str = ""
    required_references: List[str] = Field(default_factory=list)
    lighting: str = "Volumetric god rays"
    atmosphere: str = "none"
    color_grade: str = ""
    animation: str = "None"
    transition: str = "Crossfade"
    music_cue: str = ""
    sfx: str = "none"
    ambience: str = "none"
    audio_lead_in_sec: float = 0.0
    audio_trail_out_sec: float = 0.0
    room_tone_db: float = 0.0
    stereo_pan: float = 0.0
    acoustic_space: str = "auto"
    overlay_text: str = ""
    overlay_kind: str = "Title"
    characters: List[str] = Field(default_factory=list)
    environment: str = ""
    objects: List[str] = Field(default_factory=list)
    stock_query: str = ""
    duration: float = 0.0
    source: str = "original_motion"  # original_motion | ai_image | stock_video | ai_video | comfyui_local | comfyui_remote | flow_manual | upload
    video_source: str = Field(default="original_motion", alias="videoSource")
    motion_preset: str = "dolly_in"
    depth_intensity: str = "medium"
    depth_dof: float = 0.15
    procedural_template: str = Field(default="3d_bar_chart", alias="proceduralTemplate")
    procedural_props: Dict[str, Any] = Field(default_factory=dict, alias="proceduralProps")

    @field_validator("dialogue", mode="before")
    @classmethod
    def _dlg(cls, v):
        if not v:
            return []
        if isinstance(v, str):
            out = []
            for ln in v.split("\n"):
                if ":" in ln:
                    a, b = ln.split(":", 1)
                    out.append({"speaker": a.strip(), "line": b.strip()})
            return out
        return [x if isinstance(x, dict) else {"speaker": "", "line": _s(x)} for x in v]

    @field_validator("characters", mode="before")
    @classmethod
    def _chars(cls, v):
        if not v:
            return []
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return [_s(x) for x in v]

    @field_validator("objects", "required_references", mode="before")
    @classmethod
    def _list_of_text(cls, value):
        if not value:
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [_s(item) for item in value if _s(item)]

    @field_validator("world_state_tags", "world_state_clears", mode="before")
    @classmethod
    def _world_state_list(cls, value):
        if not value:
            return []
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",")]
        return list(dict.fromkeys(_s(item)[:160] for item in value if _s(item)))

    @field_validator("continuity_mode", mode="before")
    @classmethod
    def _continuity_mode(cls, value):
        value = str(value or "jump_to").strip().lower()
        return value if value in ("extend", "jump_to") else "jump_to"

    @field_validator("eyeline_direction", mode="before")
    @classmethod
    def _eyeline_direction(cls, value):
        value = str(value or "center").strip().lower()
        return value if value in ("left", "right", "center", "camera") else "center"

    @field_validator("dramatic_pause_sec", mode="before")
    @classmethod
    def _dramatic_pause(cls, value):
        try:
            return min(30.0, max(0.0, float(value or 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @field_validator("duration", mode="before")
    @classmethod
    def _dur(cls, v):
        try:
            return float(re.findall(r"[\d.]+", str(v))[0]) if v not in (None, "") else 0.0
        except (IndexError, ValueError):
            return 0.0

    @field_validator("audio_lead_in_sec", "audio_trail_out_sec", "room_tone_db", "stereo_pan", mode="before")
    @classmethod
    def _audio_float(cls, value):
        try:
            number = float(value or 0.0)
            return number if math.isfinite(number) else 0.0
        except (TypeError, ValueError):
            return 0.0

    @field_validator("audio_lead_in_sec", mode="after")
    @classmethod
    def _audio_lead_range(cls, value):
        return float(min(2.0, max(0.0, value)))

    @field_validator("audio_trail_out_sec", mode="after")
    @classmethod
    def _audio_trail_range(cls, value):
        return float(min(3.0, max(0.0, value)))

    @field_validator("room_tone_db", mode="after")
    @classmethod
    def _room_tone_range(cls, value):
        return float(min(0.0, max(-80.0, value)))

    @field_validator("stereo_pan", mode="after")
    @classmethod
    def _stereo_pan_range(cls, value):
        return float(min(1.0, max(-1.0, value)))

    @field_validator("acoustic_space", mode="before")
    @classmethod
    def _acoustic_space(cls, value):
        value = str(value or "auto").strip().lower()
        return value if value in ("auto", "dry", "small_room", "large_hall", "outdoor_street",
                                  "forest", "cave", "car_interior", "phone_call") else "auto"

    @field_validator("title", "act", "purpose", "narration", "screenplay_heading", "subtext", "emotion", "image_prompt", "video_prompt", "negative_prompt",
                     "camera_position", "depth_of_field", "background_activity", "movement_direction",
                     "opening_frame", "ending_frame", "generation_method",
                     "overlay_text", "environment", "stock_query", "music_cue", mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)

    def normalise(self, style: str, default_duration: float) -> "Scene":
        """Snaps free-text LLM values onto the renderer's supported vocabulary."""
        self.camera_move = cinema.closest(self.camera_move, list(cinema.CAMERA_MOVES), "Slow dolly in")
        self.camera_angle = cinema.closest(self.camera_angle, cinema.CAMERA_ANGLES, "Eye level")
        self.shot_type = cinema.closest(self.shot_type, cinema.SHOT_TYPES, "Wide establishing")
        self.lighting = cinema.closest(self.lighting, cinema.LIGHTING, "Volumetric god rays")
        atmo = {v.lower(): k for k, v in cinema.ATMOSPHERES.items()}
        a = str(self.atmosphere or "none").lower()
        self.atmosphere = a if a in cinema.ATMOSPHERES else atmo.get(a) or next(
            (k for k in cinema.ATMOSPHERES if k != "none" and k.replace("_", " ") in a), "none")
        if self.color_grade:
            self.color_grade = cinema.closest(self.color_grade, list(cinema.GRADES), "")
        self.animation = cinema.closest(self.animation, cinema.ANIMATION_EFFECTS, "None")
        self.transition = cinema.closest(self.transition, list(cinema.TRANSITIONS), "Crossfade")
        self.sfx = cinema.closest(str(self.sfx or "none").lower(), cinema.SFX, "none")
        self.ambience = cinema.closest(str(self.ambience or "none").lower(), cinema.AMBIENCES, "none")
        cue = str(self.music_cue or "").lower()
        self.music_cue = next((c for c in ("calm", "build", "climax", "tension", "resolve", "silence") if c in cue), "")
        self.overlay_kind = cinema.closest(self.overlay_kind, ["Title", "Subtitle", "Lower third", "Chapter"], "Title")
        if self.source not in ("original_motion", "ai_image", "stock_video", "ai_video",
                               "comfyui_local", "comfyui_remote", "flow_manual", "upload"):
            self.source = "ai_image"
        if self.duration <= 0:
            self.duration = default_duration
        self.duration = float(min(30.0, max(2.0, self.duration)))
        self.audio_lead_in_sec = float(min(2.0, max(0.0, self.audio_lead_in_sec)))
        self.audio_trail_out_sec = float(min(3.0, max(0.0, self.audio_trail_out_sec)))
        self.room_tone_db = float(min(0.0, max(-80.0, self.room_tone_db)))
        self.stereo_pan = float(min(1.0, max(-1.0, self.stereo_pan)))
        if not self.stock_query:
            self.stock_query = " ".join(re.findall(r"[A-Za-z]+", self.image_prompt)[:4])
        if not self.video_prompt:
            self.video_prompt = f"{self.image_prompt}. Camera: {self.camera_move.lower()}, {self.shot_type.lower()}."
        return self


class CinematicPlan(BaseModel):
    title: str = ""
    logline: str = ""
    genre: str = ""
    hook: str = ""
    storyline: str = ""
    characters: List[Character] = Field(default_factory=list)
    environments: List[Environment] = Field(default_factory=list)
    objects: List[StoryObject] = Field(default_factory=list)
    visual_identity: str = ""
    music_mood: str = "epic"
    ending: str = ""
    youtube_title: str = ""
    youtube_description: str = ""
    tags: List[str] = Field(default_factory=list)
    research_sources: List[str] = Field(default_factory=list)
    scenes: List[Scene] = Field(default_factory=list)
    models_used: List[str] = Field(default_factory=list)

    @field_validator("title", "logline", "genre", "hook", "storyline", "visual_identity", "ending", "youtube_title",
                     "youtube_description", mode="before")
    @classmethod
    def _str(cls, v):
        return _s(v)

    @field_validator("tags", mode="before")
    @classmethod
    def _tags(cls, v):
        if isinstance(v, str):
            return [t.strip().lstrip("#") for t in v.split(",") if t.strip()]
        return [_s(t).lstrip("#") for t in (v or [])]

    @field_validator("music_mood", mode="before")
    @classmethod
    def _mood(cls, v):
        v = _s(v).lower()
        return next((m for m in cinema.MUSIC_MOODS if m in v), "epic")


def group_chapters(scenes: List[Scene]) -> List[tuple[str, List[tuple[int, Scene]]]]:
    """Return stable chapter groups while keeping the legacy flat scene list canonical."""
    groups: List[tuple[str, List[tuple[int, Scene]]]] = []
    by_name: Dict[str, List[tuple[int, Scene]]] = {}
    for index, scene in enumerate(scenes):
        name = str(scene.chapter or "").strip() or "Chapter 1"
        by_name.setdefault(name, []).append((index, scene))
    for name, items in by_name.items():
        groups.append((name, items))
    return groups


VOCAB = (
    f"camera_move one of: {', '.join(cinema.CAMERA_MOVES)}.\n"
    f"camera_angle one of: {', '.join(cinema.CAMERA_ANGLES)}.\n"
    f"shot_type one of: {', '.join(cinema.SHOT_TYPES)}.\n"
    f"lighting one of: {', '.join(cinema.LIGHTING)}.\n"
    f"atmosphere one of: {', '.join(cinema.ATMOSPHERES)}.\n"
    f"transition one of: {', '.join(cinema.TRANSITIONS)}.\n"
    f"animation one of: {', '.join(cinema.ANIMATION_EFFECTS)} (use sparingly: Parallax depth for scenic or "
    f"character reveals, Lens flare sweep for sun/neon/hero moments, Pulse glow for magic/tech, Subtle breathing "
    f"zoom for quiet emotional beats; None for most scenes).\n"
    f"music_cue one of: calm, build, tension, climax, resolve, silence.\n"
    f"sfx one of: {', '.join(cinema.SFX)}. ambience one of: {', '.join(cinema.AMBIENCES)}.\n"
    f"overlay_kind one of: Title, Subtitle, Lower third, Chapter (overlay_text usually empty; use for opening title, "
    f"chapter cards, place/date captions).\n"
)


def _treatment_prompt(idea: str, style: str, n: int, dur: float, language: str, tone: str, audience: str,
                      extra: str, channel_name: str = "", voice_branding: bool = False,
                      target_minutes: float = 0.0, production_mode: str = "youtube_narrated") -> str:
    if target_minutes <= 0.0:
        target_minutes = (n * dur) / 60.0
    total_words = int(target_minutes * 60 * WORDS_PER_SEC)
    words_per_scene = max(16, int(total_words / max(1, n)))

    brand_instr = ""
    if channel_name.strip() and voice_branding:
        brand_instr = (
            f"\nCHANNEL BRANDING (for '{channel_name.strip()}'):\n"
            f"- In Scene 1 after the opening hook, warmly introduce or welcome viewers to '{channel_name.strip()}'.\n"
            f"- In Scene {n} (final scene), naturally ask viewers to like and subscribe to '{channel_name.strip()}' for more.\n"
        )

    timing_instr = (
        f"\nTARGET DURATION & TIMING PACING:\n"
        f"- Target total runtime: {target_minutes:.1f} minutes (~{int(target_minutes * 60)} seconds across {n} scenes).\n"
        f"- Each scene is approximately {dur:.1f} seconds long, requiring ~{words_per_scene} spoken words per scene (~{total_words} words total).\n"
    )

    screenplay_instruction = (
        "\nPRODUCTION MODE: CINEMA SCREENPLAY. Plan visual, character-led scenes with concise Fountain-style "
        "scene headings, physical action, playable subtext, dialogue, and deliberate dramatic pauses. Do not rely "
        "on explanatory voice-over; coverage will be split into multiple shots.\n"
        if production_mode == "cinema_screenplay" else ""
    )
    return (
        f"Create a cinematic film treatment.\nIDEA: {idea}\nVISUAL STYLE: {style}\nTONE: {tone or 'cinematic'}\n"
        f"AUDIENCE: {audience or 'general YouTube audience'}\nLANGUAGE for narration/titles: {language}\n"
        f"SCENES: exactly {n} (each ~{dur:.1f}s).\n{screenplay_instruction}{brand_instr}{timing_instr}{extra}\n"
        "Return JSON with keys: title, logline, genre, hook (first-5-seconds hook line), storyline (6-10 sentences "
        "with a clear beginning, rising conflict, climax and resolution), characters (array of {id, name, role, look, "
        "age_range, face, hair, eye_colour, body_proportions, clothing, accessories, distinctive_features, "
        "personality, voice}; 'look' and details must be reusable and consistent; max 6), "
        "environments (array of {id, name, look, architecture, layout, palette, weather, time_of_day, lighting, "
        "background_elements, props}; max 8), objects (array of {id, name, description}; only recurring story-important "
        "props, max 12), visual_identity (palette, lenses, lighting signature), "
        "music_mood (one of epic, dark, uplifting, mysterious, emotional, tense, ambient), ending, youtube_title, "
        "youtube_description (2-3 sentences), tags (10 strings), beats (array of EXACTLY "
        f"{n} strings, one per scene, each 'Act N - what happens on screen', in story order, with escalating "
        "stakes, a climax around 75-85% and an emotional ending)."
    )


def _scenes_prompt(treat: dict, style: str, beats: List[str], start_index: int, total: int, dur: float,
                   language: str, prev_summary: str, fixed_narration: Optional[List[str]] = None,
                   channel_name: str = "", voice_branding: bool = False,
                   production_mode: str = "youtube_narrated") -> str:
    chars = "\n".join(
        "- " + c.get("name", "") + ": " + "; ".join(
            str(c.get(key, "")).strip() for key in
            ("look", "age_range", "face", "hair", "eye_colour", "body_proportions", "clothing",
             "accessories", "distinctive_features") if c.get(key)
        )
        for c in treat.get("characters", [])[:6]
    ) or "- none"
    envs = "\n".join(
        "- " + e.get("name", "") + ": " + "; ".join(
            str(e.get(key, "")).strip() for key in
            ("look", "architecture", "layout", "palette", "weather", "time_of_day", "lighting",
             "background_elements", "props") if e.get(key)
        )
        for e in treat.get("environments", [])[:8]
    ) or "- none"
    objects = "\n".join(
        f"- {item.get('name')}: {item.get('description')}"
        for item in treat.get("objects", [])[:12]
    ) or "- none"
    words = max(16, int(dur * WORDS_PER_SEC))
    beat_lines = "\n".join(f"{start_index + i + 1}. {b}" for i, b in enumerate(beats))

    brand_notes = ""
    if channel_name.strip() and voice_branding:
        if start_index == 0:
            brand_notes += f" In Scene 1 narration, after the hook, briefly welcome viewers to '{channel_name.strip()}'."
        if start_index + len(beats) >= total:
            brand_notes += f" In Scene {total} (final scene) narration, include a smooth call to like and subscribe to '{channel_name.strip()}'."

    if production_mode == "cinema_screenplay":
        narr_rule = (
            "narration: empty unless essential; dialogue carries character intent, not exposition. "
            "Include screenplay_heading, subtext, dramatic_pause_sec, action and dialogue. "
            "Keep action playable and visual; use dialogue only where dramatically motivated."
        )
    else:
        narr_rule = (f"narration: {language}, about {words} words (it is spoken over a {dur:.1f}s shot), vivid, "
                     f"cinematic, no scene numbers.{brand_notes}")
    if fixed_narration:
        narr_rule = "narration: copy the provided narration EXACTLY, do not change a word"
        beat_lines = "\n".join(f"{start_index + i + 1}. NARRATION: {t}" for i, t in enumerate(fixed_narration))
    return (
        f"FILM: {treat.get('title')} - {treat.get('logline')}\nSTYLE: {style}\nVISUAL IDENTITY: "
        f"{treat.get('visual_identity')}\nSTORY: {treat.get('storyline')}\n"
        f"RESEARCH SOURCES (use exact entries for quote_evidence_card only):\n"
        f"{json.dumps(treat.get('research_sources') or [], ensure_ascii=False)}\n"
        f"CHARACTERS:\n{chars}\nENVIRONMENTS:\n{envs}\nOBJECT BIBLE:\n{objects}\n"
        f"PREVIOUS SCENE: {prev_summary or 'this is the opening'}\n\n"
        f"Write scenes {start_index + 1}-{start_index + len(beats)} of {total} for these beats:\n{beat_lines}\n\n"
        f"Return JSON {{\"scenes\": [...]}} with EXACTLY {len(beats)} objects in order. Each object keys: title, act, "
        "purpose (why this shot matters in the story), "
        f"{narr_rule}; screenplay_heading; subtext; dramatic_pause_sec; dialogue (array of {{speaker, line}}, optional, short); "
        "continuity_mode (extend or jump_to); eyeline_direction (left, right, center, camera); "
        "world_state_tags and world_state_clears (arrays of persistent physical-state strings); emotion; image_prompt (60-90 words, "
        "a single frozen cinematic frame: subject, action, composition, lens, lighting, colour, mood, background, "
        "repeat the exact character look text for any character shown, no text/logos); video_prompt (motion "
        "description for an AI video model: subject motion + camera motion); negative_prompt (comma list of things "
        "to avoid); camera_move; camera_angle; camera_position; shot_type; depth_of_field; background_activity; "
        "movement_direction; opening_frame; ending_frame; generation_method; required_references (array of character, "
        "environment, object or style names); objects (important props shown); lighting; atmosphere; animation; "
        "transition (into the NEXT scene); "
        "music_cue; sfx; ambience; overlay_text; overlay_kind; characters (names shown); environment (name); "
        "objects (names from the Object Bible that are visible); "
        "stock_query (2-4 plain English words to find matching stock footage); videoSource (default "
        "\"original_motion\", use \"procedural_3d_2d\" for roughly 20-30% of scenes whose narration contains a "
        "statistic, money amount, date, comparison, or a verified fact); proceduralTemplate (one of "
        "\"3d_bar_chart\", \"3d_stat_callout\", \"comparison_split\", \"timeline_journey\", \"process_flow\", "
        "\"quote_evidence_card\", \"2d_character_explainer\", \"kinetic_hook_title\", \"map_route_animator\", or "
        "\"3d_model_showcase\"); proceduralProps (strict JSON matching that template; quote_evidence_card "
        "MUST cite an exact source supplied in Story/research sources and MUST NOT invent a citation). Use "
        "\"original_motion\" and empty proceduralProps for ordinary narrative scenes.\n"
        "Procedural property shapes: 3d_bar_chart={\"subtitle\":\"...\",\"unit\":\"...\",\"bars\":[{\"label\":\"...\","
        "\"value\":12}]}; 3d_stat_callout={\"value\":12,\"prefix\":\"$\",\"suffix\":\"\",\"subtitle\":\"...\"}; "
        "comparison_split={\"left\":{\"label\":\"A\",\"metrics\":[{\"label\":\"...\",\"value\":\"...\"}]},"
        "\"right\":{\"label\":\"B\",\"metrics\":[{\"label\":\"...\",\"value\":\"...\"}]},\"winner\":\"A\"}; "
        "timeline_journey={\"milestones\":[{\"year\":\"...\",\"label\":\"...\",\"caption\":\"...\"}]}; "
        "process_flow={\"steps\":[{\"label\":\"...\",\"caption\":\"...\"}]}; "
        "quote_evidence_card={\"quote\":\"...\",\"source\":\"exact user-provided source\",\"context\":\"...\"}.\n"
        "2d_character_explainer={\"characterName\":\"...\",\"emotion\":\"explaining\",\"mouthStateTimeline\":[]}; "
        "kinetic_hook_title={\"hookText\":\"...\",\"kicker\":\"WATCH THIS\"}; "
        "map_route_animator={\"cities\":[{\"name\":\"A\",\"longitude\":-73.9,\"latitude\":40.7},"
        "{\"name\":\"B\",\"longitude\":2.3,\"latitude\":48.9}],\"routes\":[{\"from\":\"A\",\"to\":\"B\","
        "\"label\":\"...\"}],\"highlightCountries\":[\"840\"],\"mapCenter\":{\"longitude\":0,\"latitude\":20},"
        "\"zoom\":1}; 3d_model_showcase={\"modelUrl\":\"models/<uploaded-file>.glb\","
        "\"calloutTitle\":\"...\"}. Use numeric ISO-3166 country codes for map highlights. "
        "Only use modelUrl values returned by the Studio model uploader. "
        "Vary shot types and camera moves for rhythm (wide -> medium -> close-up), use the opening scene for an "
        "establishing shot and a Title overlay with the film title, and keep continuity of characters and places.\n"
        + VOCAB
    )


SYSTEM = ("You are an award-winning film director, screenwriter and cinematographer. You plan visually stunning, "
          "emotionally engaging short films for YouTube. Reply with strict JSON only.")


def _split_even(items: List[Any], size: int) -> List[List[Any]]:
    return [items[i: i + size] for i in range(0, len(items), size)]


def extract_verified_facts(text: str, source: str = "User-provided transcript") -> Dict[str, Any]:
    """Extracts source-bound facts without elevating unsupported model guesses to verified claims."""
    content = str(text or "").strip()[:20000]
    if not content:
        raise ValueError("Paste article or transcript text first.")

    def validate(data):
        if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
            raise ValueError("Fact extractor returned an invalid object.")
        facts = []
        for item in data["facts"][:20]:
            if not isinstance(item, dict):
                continue
            statement = _s(item.get("statement"))
            citation = source
            if statement:
                facts.append({"statement": statement[:500], "citation": citation[:500]})
        statistics = data.get("key_statistics", [])
        if not isinstance(statistics, list):
            statistics = []
        safe_statistics = []
        for item in statistics[:20]:
            if isinstance(item, dict):
                label, value = _s(item.get("label")), _s(item.get("value"))
                if label and value:
                    safe_statistics.append({"label": label[:150], "value": value[:100]})
        return {"facts": facts, "key_statistics": safe_statistics}

    prompt = (
        "Extract only facts explicitly present in this source. Return JSON with facts: "
        "[{statement,citation}] and key_statistics: [{label,value}]. "
        "Citations must be exactly the supplied source identifier. Do not infer, embellish, or invent facts. "
        "If the source does not support a claim, omit it. SOURCE: " + source + "\nTEXT:\n" + content
    )
    extracted, _ = llm.complete_json(
        "You are a careful source-grounded fact extractor. Return strict JSON only.",
        prompt, task="fast", max_tokens=1600, temperature=0.1, validate=validate, use_cache=False,
    )
    return extracted


def split_script(script: str, n: int) -> List[str]:
    """Deterministically splits a pasted script into n narration chunks at sentence boundaries."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n{2,}", script.strip()) if s.strip()]
    if not sents:
        return []
    n = max(1, min(n, len(sents)))
    total = sum(len(s.split()) for s in sents)
    out, cur, acc = [], [], 0
    for i, s in enumerate(sents):
        cur.append(s)
        acc += len(s.split())
        slots_left = n - len(out) - 1  # chunks still needed after this one
        sents_left = len(sents) - i - 1
        if slots_left > 0 and (acc >= total * (len(out) + 1) / n or sents_left <= slots_left):
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


class ScreenplayBeat(BaseModel):
    heading: str = ""
    action: str = ""
    dialogue: List[DialogueLine] = Field(default_factory=list)
    subtext: str = ""
    pause_duration_sec: float = 0.0
    world_state_tags: List[str] = Field(default_factory=list)
    world_state_clears: List[str] = Field(default_factory=list)


_FOUNTAIN_HEADING = re.compile(r"^(?:INT\.|EXT\.|INT/EXT\.|I/E\.)\s+", re.IGNORECASE)
_PAUSE_LINE = re.compile(r"^\[?\s*(?:dramatic\s+)?pause(?:\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s?)?\s*\]?$", re.IGNORECASE)


def parse_fountain_screenplay(text: str) -> List[ScreenplayBeat]:
    """Parse common Fountain scene headings, action, character cues, dialogue and optional annotations."""
    beats: List[ScreenplayBeat] = []
    current: Optional[dict] = None
    speaker = ""
    dialogue_lines: List[str] = []
    action_lines: List[str] = []
    subtext_lines: List[str] = []
    current_pause = 0.0
    states: List[str] = []
    clears: List[str] = []

    def finish_dialogue():
        nonlocal speaker, dialogue_lines
        line = " ".join(part.strip() for part in dialogue_lines if part.strip()).strip()
        if speaker and line and current is not None:
            current["dialogue"].append(DialogueLine(speaker=speaker, line=line))
        speaker, dialogue_lines = "", []

    def finish_beat():
        nonlocal current, action_lines, subtext_lines, current_pause, states, clears
        finish_dialogue()
        if current is None:
            return
        current["action"] = " ".join(action_lines).strip()
        current["subtext"] = " ".join(subtext_lines).strip()
        current["pause_duration_sec"] = current_pause
        current["world_state_tags"] = states
        current["world_state_clears"] = clears
        if current["heading"] or current["action"] or current["dialogue"]:
            beats.append(ScreenplayBeat(**current))
        current, action_lines, subtext_lines = None, [], []
        current_pause, states, clears = 0.0, [], []

    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            finish_dialogue()
            continue
        if line.casefold() in {"fade in:", "cut to:", "fade out.", "the end"}:
            finish_dialogue()
            continue
        if _FOUNTAIN_HEADING.match(line):
            finish_beat()
            current = {"heading": line, "dialogue": []}
            continue
        if current is None:
            current = {"heading": "", "dialogue": []}
        pause = _PAUSE_LINE.match(line)
        if pause:
            finish_dialogue()
            current_pause = float(pause.group(1) or 1.0)
            continue
        if line.casefold().startswith("subtext:"):
            finish_dialogue()
            subtext_lines.append(line.split(":", 1)[1].strip())
            continue
        if line.casefold().startswith("state:"):
            finish_dialogue()
            state = line.split(":", 1)[1].strip()
            if state:
                states.append(state)
            continue
        if line.casefold().startswith("clear:"):
            finish_dialogue()
            state = line.split(":", 1)[1].strip()
            if state:
                clears.append(state)
            continue
        cue = re.fullmatch(r"[A-Z][A-Z0-9 .()'-]{0,48}", line)
        if cue and not _FOUNTAIN_HEADING.match(line) and line.casefold() not in {
            "fade in:", "cut to:", "fade out.", "the end",
        }:
            finish_dialogue()
            speaker = re.sub(r"\s*\([^)]*\)\s*$", "", line).strip()
            continue
        if speaker:
            dialogue_lines.append(line)
        else:
            action_lines.append(line)
    finish_beat()
    return beats


def _coverage_scenes(scene: Scene, duration: float) -> List[Scene]:
    """Split a dramatic beat into short, editable coverage shots without creating narration slides."""
    dialogue = list(scene.dialogue)
    speakers = list(dict.fromkeys(line.speaker for line in dialogue if line.speaker))
    primary = speakers[0] if speakers else (scene.characters[0] if scene.characters else "Subject")
    secondary = speakers[1] if len(speakers) > 1 else primary
    action = scene.action or scene.purpose or scene.title
    heading = scene.screenplay_heading or scene.environment or "the established location"
    coverage = [
        ("Establishing", "Wide establishing", "center", [], f"Establish {heading}; {action}"),
        (f"Over-the-Shoulder · {primary}", "Over the shoulder", "left", dialogue[:1],
         f"Over the shoulder of {primary}, listening as the exchange begins; {action}"),
        (f"Close-Up · {secondary}", "Close-up", "right", dialogue[1:] or dialogue[:1],
         f"Close on {secondary}'s face as the words land; reveal subtext through expression, not narration."),
        (f"Silent Reaction · {primary}", "Close-up", "left", [],
         f"Hold on {primary}'s silent reaction after the line; {scene.subtext or 'let the pause carry the emotion'}."),
    ]
    visible_prop = re.search(r"\b(key|letter|photograph|photo|phone|watch|ring|glasses|weapon|map|door|glass)\b",
                             f"{action} {scene.image_prompt}", re.IGNORECASE)
    if visible_prop:
        coverage.append((f"Prop Insert · {visible_prop.group(1).title()}", "Insert detail", "center", [],
                         f"Insert detail of the {visible_prop.group(1)}; show its physical state and relation to the action."))
    count = len(coverage)
    shot_duration = max(2.0, min(30.0, float(duration or scene.duration or 6.0) / count))
    shots = []
    for index, (suffix, shot_type, eyeline, lines, shot_action) in enumerate(coverage):
        clone = scene.model_copy(deep=True)
        clone.id = uuid.uuid4().hex[:8]
        clone.title = f"{scene.title or 'Screenplay beat'} · {suffix}"[:160]
        clone.duration = max(shot_duration, scene.dramatic_pause_sec) \
            if suffix.startswith("Silent Reaction") else shot_duration
        clone.shot_type = cinema.closest(shot_type, cinema.SHOT_TYPES, "Close-up")
        if suffix.startswith("Over-the-Shoulder"):
            clone.camera_angle = "Over-the-shoulder"
        clone.eyeline_direction = eyeline
        clone.action = shot_action
        clone.narration = ""
        clone.dialogue = lines
        clone.image_prompt = (
            f"{heading}. {shot_action}. {scene.subtext} Cinematic coverage, {clone.shot_type.lower()}, "
            f"preserve character, wardrobe, environment and lighting continuity."
        )[:1800]
        clone.video_prompt = (
            f"Shot coverage: {suffix}. {shot_action}. Camera: {clone.camera_move}. "
            f"Preserve the same moment, character positions, lighting and screen direction."
        )[:1800]
        if index:
            clone.overlay_text = ""
            clone.overlay_kind = "Title"
        shots.append(clone)
    return shots


def plan_from_fountain(text: str, idea: str, style: str = "Hollywood Blockbuster",
                       scene_duration: float = 6.0, max_scenes: int = MAX_SCENES) -> CinematicPlan:
    beats = parse_fountain_screenplay(text)
    if not beats:
        raise ValueError("No screenplay beats found. Add an INT./EXT. scene heading or action/dialogue.")
    scenes: List[Scene] = []
    for beat_index, beat in enumerate(beats):
        if len(scenes) >= max_scenes:
            break
        character_names = list(dict.fromkeys(line.speaker for line in beat.dialogue if line.speaker))
        title = beat.heading or f"Screenplay beat {beat_index + 1}"
        base = Scene(
            title=title, screenplay_heading=beat.heading, action=beat.action, subtext=beat.subtext,
            dramatic_pause_sec=beat.pause_duration_sec, dialogue=beat.dialogue,
            characters=character_names, duration=scene_duration, continuity_mode="jump_to",
            world_state_tags=beat.world_state_tags, world_state_clears=beat.world_state_clears,
            narration="",
        ).normalise(style, scene_duration)
        coverage = _coverage_scenes(base, scene_duration)
        if len(scenes) + len(coverage) > max_scenes:
            break
        scenes.extend(coverage)
    for index, scene in enumerate(scenes):
        if index:
            scene.continuity_mode = "jump_to"
    title = idea or next((beat.heading for beat in beats if beat.heading), "Untitled screenplay")
    return CinematicPlan(
        title=title[:160], logline=idea, storyline=str(text or "")[:6000],
        characters=[
            Character(name=name, role="Screenplay character")
            for name in dict.fromkeys(line.speaker for beat in beats for line in beat.dialogue if line.speaker)
        ],
        scenes=scenes[:max_scenes],
    )


def generate_plan(
    idea: str,
    style: str = "Hollywood Blockbuster",
    n_scenes: int = 8,
    scene_duration: float = 6.0,
    language: str = "English",
    tone: str = "",
    audience: str = "",
    script: str = "",
    extra: str = "",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    batch_size: int = 6,
    workers: int = 3,
    channel_name: str = "",
    voice_branding: bool = False,
    target_minutes: float = 0.0,
    production_mode: str = "youtube_narrated",
) -> CinematicPlan:
    n_scenes = int(max(1, min(MAX_SCENES, n_scenes)))
    if production_mode == "cinema_screenplay":
        n_scenes = min(n_scenes, MAX_SCENES // 5)
    fixed: Optional[List[str]] = None
    if script.strip():
        fixed = split_script(script, n_scenes)
        n_scenes = len(fixed)
        extra += "\nThe narration script is provided by the user; beats must follow it:\n" + script[:6000]
    if progress:
        progress(0.03, "Writing story treatment, characters and beats")

    def validate_treat(d):
        if not isinstance(d, dict):
            raise ValueError("treatment is not an object")
        beats = d.get("beats") or []
        if not isinstance(beats, list) or len(beats) < max(1, int(n_scenes * 0.6)):
            raise ValueError(f"expected {n_scenes} beats, got {len(beats) if isinstance(beats, list) else 0}")
        return d

    treat, model_a = llm.complete_json(
        SYSTEM,
        _treatment_prompt(idea, style, n_scenes, scene_duration, language, tone, audience, extra,
                          channel_name=channel_name, voice_branding=voice_branding, target_minutes=target_minutes,
                          production_mode=production_mode),
        task="creative", max_tokens=min(16000, 3500 + n_scenes * 90), temperature=0.85,
        validate=validate_treat, log=log)
    beats = [_s(b) for b in treat.get("beats", [])][:n_scenes]
    while len(beats) < n_scenes:
        beats.append(f"Continuation of the story, part {len(beats) + 1}")
    if log:
        log(f"📝 Treatment by {model_a}: “{treat.get('title', '')}” with {len(beats)} beats")
    plan = CinematicPlan(**{k: v for k, v in treat.items() if k in CinematicPlan.model_fields and k != "scenes"})
    plan.models_used.append(model_a)
    batches = _split_even(list(range(n_scenes)), batch_size)
    providers = llm.available_backends()
    # Spread batches across providers so no single free tier hits its rate limit.
    rotation = [p for p in ("groq", "gemini", "openrouter", "cloudflare") if p in providers] or [None]
    results: Dict[int, List[dict]] = {}
    done = [0]

    def run_batch(bi: int, idxs: List[int]) -> List[dict]:
        prev = beats[idxs[0] - 1] if idxs[0] > 0 else ""
        b_beats = [beats[i] for i in idxs]
        b_fixed = [fixed[i] for i in idxs] if fixed else None

        def validate(d):
            sc = d.get("scenes") if isinstance(d, dict) else d
            if not isinstance(sc, list) or len(sc) < len(idxs):
                raise ValueError(f"expected {len(idxs)} scenes, got {len(sc) if isinstance(sc, list) else 0}")
            return sc[: len(idxs)]

        data, model = llm.complete_json(
            SYSTEM,
            _scenes_prompt(treat, style, b_beats, idxs[0], n_scenes, scene_duration, language, prev, b_fixed,
                           channel_name=channel_name, voice_branding=voice_branding,
                           production_mode=production_mode),
            task="scenes", max_tokens=min(12000, 900 + 520 * len(idxs)), temperature=0.75, validate=validate, log=log,
            start_provider=rotation[bi % len(rotation)])
        plan.models_used.append(model)
        return data

    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches)))) as ex:
        futs = {ex.submit(run_batch, bi, idxs): (bi, idxs) for bi, idxs in enumerate(batches)}
        for fut in cf.as_completed(futs):
            bi, idxs = futs[fut]
            try:
                results[bi] = fut.result()
            except Exception as e:
                # One retry in halves (smaller requests survive token limits better).
                if log:
                    log(f"⚠️ Scene batch {bi + 1} failed ({str(e)[:100]}), retrying in smaller parts")
                parts = []
                for half in _split_even(idxs, max(1, len(idxs) // 2)):
                    parts.extend(run_batch(bi + 1, half))
                results[bi] = parts
            done[0] += 1
            if progress:
                progress(0.1 + 0.85 * done[0] / len(batches), f"Scene breakdowns {done[0]}/{len(batches)} batches")
    scenes: List[Scene] = []
    for bi in range(len(batches)):
        for raw in results[bi]:
            raw_scene = raw or {}
            scene_values = {}
            for name, field_info in Scene.model_fields.items():
                if name == "id":
                    continue
                alias = field_info.alias
                if name in raw_scene:
                    scene_values[name] = raw_scene[name]
                elif alias and alias in raw_scene:
                    scene_values[name] = raw_scene[alias]
            sc = Scene(**scene_values)
            scene_index = len(scenes)
            if not isinstance(raw_scene.get("chapter"), str) or not raw_scene["chapter"].strip():
                sc.chapter = f"Chapter {scene_index // 10 + 1}"
            scenes.append(sc.normalise(style, scene_duration))
    if fixed:
        for sc, txt in zip(scenes, fixed):
            sc.narration = txt
    plan.scenes = scenes[:n_scenes]
    if production_mode == "cinema_screenplay":
        plan.scenes = [shot for scene in plan.scenes for shot in _coverage_scenes(scene, scene_duration)]
        plan.scenes = plan.scenes[:MAX_SCENES]
    if plan.scenes and not plan.scenes[0].overlay_text:
        plan.scenes[0].overlay_text = plan.title
        plan.scenes[0].overlay_kind = "Title"
    if progress:
        progress(1.0, "Plan ready")
    return plan


def regenerate_scene(plan: CinematicPlan, index: int, style: str, scene_duration: float, language: str,
                     feedback: str = "", log=None) -> Scene:
    treat = plan.model_dump()
    sc = plan.scenes[index]
    beat = f"{sc.title}: {sc.narration}" + (f"\nDIRECTOR NOTES (apply these): {feedback}" if feedback else "")
    prev = plan.scenes[index - 1].narration if index > 0 else ""
    data, model = llm.complete_json(
        SYSTEM, _scenes_prompt(treat, style, [beat], index, len(plan.scenes), scene_duration, language, prev),
        task="scenes", max_tokens=1800, temperature=0.9, use_cache=False, log=log,
        validate=lambda d: (d.get("scenes") if isinstance(d, dict) else d)[:1] or (_ for _ in ()).throw(ValueError("empty")))
    raw_scene = data[0]
    scene_values = {}
    for name, field_info in Scene.model_fields.items():
        if name == "id":
            continue
        alias = field_info.alias
        if name in raw_scene:
            scene_values[name] = raw_scene[name]
        elif alias and alias in raw_scene:
            scene_values[name] = raw_scene[alias]
    new = Scene(**scene_values)
    new.id = sc.id
    new.source = sc.source
    new.chapter = sc.chapter
    return new.normalise(style, scene_duration)


def enhance_prompt(prompt: str, style: str, log=None) -> str:
    data, _ = llm.complete_json(
        "You are a world-class prompt engineer for cinematic AI image models. Reply with JSON only.",
        f"Rewrite this into a single vivid, highly detailed cinematic image prompt (70-110 words) for the style "
        f"'{style}': subject, action, composition, lens, lighting, colour palette, atmosphere, textures, mood. "
        f"No text, no logos.\nPROMPT: {prompt}\nReturn {{\"prompt\": \"...\"}}",
        task="fast", max_tokens=900, temperature=0.8, use_cache=False, log=log,
        validate=lambda d: d if isinstance(d, dict) and len(_s(d.get("prompt"))) > 20 else (_ for _ in ()).throw(
            ValueError("no prompt")))
    return _s(data["prompt"])


AUTO_KEYS = {
    "style": list(cinema.STYLES), "aspect": list(cinema.ASPECTS), "grade": list(cinema.GRADES),
    "atmosphere": list(cinema.ATMOSPHERES), "music_mood": cinema.MUSIC_MOODS,
    "subtitle_style": list(cinema.SUBTITLE_STYLES), "voice_gender": ["male", "female"],
}


def auto_cinematic(idea: str, log=None) -> Dict[str, Any]:
    """AI chooses optimal cinematic settings for the idea (Auto Cinematic Mode)."""
    opts = "\n".join(f"{k}: one of {v}" for k, v in AUTO_KEYS.items())
    data, model = llm.complete_json(
        SYSTEM,
        f"Choose the optimal production settings for this film idea.\nIDEA: {idea}\n{opts}\n"
        "scene_count: integer 4-250 (more for longer epic stories), scene_duration: seconds 4-10, "
        "camera_intensity: 0.5-1.6, letterbox: true/false (true for epic cinema), tone: short phrase, "
        "audience: short phrase, film_grain: 0-1, bloom: 0-1, halation: 0-0.5 (film highlight glow; 0 for clean/3D/"
        "commercial looks), gate_weave: true/false (true only for vintage/film-stock looks), reason: one sentence.\n"
        "Return JSON with these keys.",
        task="fast", max_tokens=900, temperature=0.4, log=log)
    out: Dict[str, Any] = {"model": model}
    for k, v in AUTO_KEYS.items():
        out[k] = cinema.closest(_s(data.get(k)), v, v[0])
    try:
        out["scene_count"] = int(max(4, min(MAX_SCENES, int(float(_s(data.get("scene_count")) or 8)))))
    except ValueError:
        out["scene_count"] = 8
    for k, lo, hi, d in (("scene_duration", 4, 10, 6), ("camera_intensity", 0.5, 1.6, 1.0), ("film_grain", 0, 1, 0.35),
                         ("bloom", 0, 1, 0.3), ("halation", 0, 0.5, 0.2)):
        try:
            out[k] = float(max(lo, min(hi, float(re.findall(r"[\d.]+", _s(data.get(k)))[0]))))
        except (IndexError, ValueError):
            out[k] = d
    out["letterbox"] = _s(data.get("letterbox")).lower() in ("true", "yes", "1")
    out["gate_weave"] = _s(data.get("gate_weave")).lower() in ("true", "yes", "1")
    out["tone"] = _s(data.get("tone"))[:80]
    out["audience"] = _s(data.get("audience"))[:80]
    out["reason"] = _s(data.get("reason"))[:240]
    return out


def build_image_prompt(plan: CinematicPlan, scene: Scene, style: str, extra_style: str = "") -> str:
    parts = [scene.image_prompt or scene.narration]
    looks = {c.name.lower(): c.visual_description() for c in plan.characters if c.name}
    for name in scene.characters:
        look = looks.get(name.lower())
        if look and look.lower()[:30] not in scene.image_prompt.lower():
            parts.append(f"{name}: {look}")
    env = next((e.visual_description() for e in plan.environments
                if e.name and e.name.lower() == scene.environment.lower()), "")
    if env and env.lower()[:30] not in scene.image_prompt.lower():
        parts.append(f"Setting: {env}")
    object_descriptions = {item.name.casefold(): item.visual_description()
                           for item in plan.objects if item.name}
    for name in scene.objects:
        description = object_descriptions.get(name.casefold())
        if description:
            parts.append(f"Important prop {name}: {description}")
    parts.append(f"{scene.shot_type}, {scene.camera_angle.lower()} angle, {scene.lighting.lower()} lighting")
    for detail in (
        f"camera position: {scene.camera_position}" if scene.camera_position else "",
        f"depth of field: {scene.depth_of_field}" if scene.depth_of_field else "",
        f"background activity: {scene.background_activity}" if scene.background_activity else "",
        f"movement direction: {scene.movement_direction}" if scene.movement_direction else "",
        f"opening frame: {scene.opening_frame}" if scene.opening_frame else "",
        f"ending frame: {scene.ending_frame}" if scene.ending_frame else "",
    ):
        if detail:
            parts.append(detail)
    if plan.visual_identity:
        parts.append(plan.visual_identity[:200])
    parts.append(cinema.style_prompt(style))
    if extra_style:
        parts.append(extra_style)
    parts.append("cinematic film still, no text, no watermark")
    return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip())[:1900]
