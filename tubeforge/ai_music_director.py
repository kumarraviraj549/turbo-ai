"""Project-specific original-music briefs, arrangements, and uniqueness protection."""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import audio
from .config import STUDIO_ROOT


COMPOSITION_STYLES = (
    "Soft cinematic piano",
    "Warm orchestral strings",
    "Gentle acoustic guitar",
    "Beautiful flute and strings",
    "Peaceful ambient",
    "Emotional piano and cello",
    "Inspiring orchestral",
    "Ethereal cinematic",
    "Nature documentary",
    "Spiritual atmosphere",
    "Relaxing instrumental",
    "Elegant minimal piano",
    "Gentle uplifting music",
    "Deep atmospheric suspense",
)

PROVIDER_LICENSES = {
    "built-in-procedural": {
        "commercial_use": "review-project-license",
        "restriction": "Use only for this TubeForge application; no third-party melody is claimed.",
        "url": "",
    },
    "ACE-Step 1.5": {
        "commercial_use": "verify-model-license",
        "restriction": "Commercial-use rights depend on the locally installed ACE-Step release and weights.",
        "url": "https://github.com/ace-step/ACE-Step",
    },
    "licensed-upload": {
        "commercial_use": "requires-upload-license",
        "restriction": "The uploader is responsible for rights, territory, and commercial-use permissions.",
        "url": "",
    },
}


def _stable_seed(text: str) -> int:
    return int(hashlib.sha256(("tubeforge-music:" + text).encode("utf-8")).hexdigest()[:16], 16)


def _story_text(project) -> str:
    plan = getattr(project, "plan", None)
    if plan is None:
        return str(project.data.get("idea", "")) if hasattr(project, "data") else ""
    values = [
        getattr(plan, "title", ""),
        getattr(plan, "logline", ""),
        getattr(plan, "genre", ""),
        getattr(plan, "storyline", ""),
        getattr(plan, "ending", ""),
        getattr(plan, "visual_identity", ""),
    ]
    for scene in getattr(plan, "scenes", []) or []:
        values.extend([
            getattr(scene, "title", ""),
            getattr(scene, "purpose", ""),
            getattr(scene, "narration", ""),
            getattr(scene, "atmosphere", ""),
        ])
    return "\n".join(str(value) for value in values if value)


def create_music_brief(project, natural_language: str = "", styles: Sequence[str] = ()) -> Dict[str, Any]:
    """Create a deterministic, project-specific composition brief without copying a seed track."""
    plan = getattr(project, "plan", None)
    settings = getattr(project, "settings", {}) or {}
    title = getattr(plan, "title", "") if plan else str(project.data.get("idea", ""))
    genre = getattr(plan, "genre", "") if plan else ""
    ending = getattr(plan, "ending", "") if plan else ""
    duration = float(settings.get("target_duration") or 120.0)
    audience = str(settings.get("audience", "") or "")
    visual = getattr(plan, "visual_identity", "") if plan else str(settings.get("style", ""))
    story = _story_text(project)

    text = "\n".join((title, genre, story, ending, natural_language, "|".join(styles)))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    keys = ("C major", "D major", "E minor", "F major", "G major", "A minor", "B minor")
    tempos = (68, 72, 76, 82, 88, 94, 102)
    emotion = "warm" if any(word in text.lower() for word in ("love", "hope", "peace", "family", "beauty")) else "cinematic"
    if any(word in text.lower() for word in ("horror", "dark", "threat", "danger", "suspense")):
        emotion = "tense"
    if "nature" in text.lower() or "documentary" in text.lower():
        emotion = "observational"

    selected_styles = [style for style in styles if style in COMPOSITION_STYLES]
    if not selected_styles:
        if emotion == "tense":
            selected_styles = ["Deep atmospheric suspense"]
        elif emotion == "observational":
            selected_styles = ["Nature documentary", "Peaceful ambient"]
        elif emotion == "warm":
            selected_styles = ["Warm orchestral strings", "Emotional piano and cello"]
        else:
            selected_styles = ["Ethereal cinematic", "Elegant minimal piano"]

    cues = []
    scenes = getattr(plan, "scenes", []) if plan else []
    for index, scene in enumerate(scenes[:250]):
        purpose = str(getattr(scene, "purpose", "") or getattr(scene, "title", "") or "development").lower()
        if index == 0:
            section = "opening"
        elif index == len(scenes) - 1:
            section = "ending"
        elif "climax" in purpose or "final" in purpose:
            section = "climax"
        elif "suspens" in purpose or "danger" in purpose:
            section = "suspense build-up"
        elif "emotion" in purpose:
            section = "emotional development"
        elif "explor" in purpose:
            section = "exploration"
        else:
            section = "establishing"
        cues.append({
            "scene_id": getattr(scene, "id", f"scene-{index + 1}"),
            "section": section,
            "intensity": 0.35 + 0.55 * (index / max(1, len(scenes) - 1)),
            "scene_purpose": purpose,
        })

    brief = {
        "id": hashlib.sha256(digest).hexdigest()[:16],
        "project_id": getattr(project, "id", ""),
        "title": title,
        "story_digest": hashlib.sha256(story.encode("utf-8")).hexdigest()[:16],
        "genre": genre,
        "duration_seconds": duration,
        "intended_audience": audience,
        "visual_style": visual,
        "ending": ending,
        "natural_language": natural_language.strip(),
        "styles": selected_styles,
        "key": keys[digest[0] % len(keys)],
        "tempo": tempos[digest[1] % len(tempos)],
        "main_melody": "original stepwise motif developed from the story's emotional contour",
        "chord_progression": ["I", "vi", "IV", "V"] if emotion != "tense" else ["i", "VI", "III", "VII"],
        "harmony": "warm thirds and sustained voices" if emotion != "tense" else "minor harmony with restrained dissonance",
        "rhythm": "gentle pulse" if emotion in ("warm", "observational") else "rubato-led cinematic pulse",
        "instruments": (
            ["piano", "cello", "soft strings", "ambient texture"]
            if "Emotional piano" in " ".join(selected_styles)
            else ["strings", "piano", "flute", "subtle percussion"]
        ),
        "arrangement": "theme introduction, emotional development, restrained climax, resolved ending",
        "emotional_intensity": 0.45 if emotion in ("warm", "observational") else 0.65,
        "calmness": 0.75 if emotion != "tense" else 0.35,
        "emotional_warmth": 0.85 if emotion in ("warm", "observational") else 0.55,
        "beauty": 0.85,
        "uplifting_intensity": 0.65 if emotion == "warm" else 0.40,
        "dramatic_intensity": 0.45 if emotion != "tense" else 0.75,
        "instrument_density": 0.55,
        "rhythmic_activity": 0.35,
        "musical_complexity": 0.45,
        "scene_cues": cues,
        "transition_rule": "gentle crossfades; avoid abrupt mood changes unless the scene cue changes to suspense or climax",
        "provider": "built-in-procedural",
        "model": "TubeForge harmonic-sequencer",
        "estimated_cost_usd": 0.0,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    brief["prompt"] = (
        f"Original instrumental film score in {brief['key']} at {brief['tempo']} BPM. "
        f"Styles: {', '.join(selected_styles)}. Emotion: {emotion}. "
        f"No vocals, no copyrighted melodies, no artist imitation. "
        f"Theme for: {title or 'cinematic project'}."
    )
    return brief


def create_scene_arrangement(project, brief: Dict[str, Any]) -> Dict[str, Any]:
    plan = getattr(project, "plan", None)
    if plan is None:
        return {"sections": [], "approved": False, "reason": "Generate a storyboard before arranging scenes."}
    cursor = 0.0
    sections = []
    for scene in getattr(plan, "scenes", []) or []:
        duration = max(0.1, float(getattr(scene, "duration", 5.0)))
        state = project.state(scene.id) if hasattr(project, "state") else {}
        cue = next((item for item in brief.get("scene_cues", []) if item["scene_id"] == scene.id),
                   {"section": "establishing", "intensity": 0.5})
        sections.append({
            "scene_id": scene.id,
            "title": getattr(scene, "title", ""),
            "start": round(cursor, 3),
            "duration": duration,
            "section": cue["section"],
            "intensity": round(float(cue["intensity"]), 3),
            "fade_in": 0.25 if cursor == 0 else 0.5,
            "fade_out": 0.5,
            "duck_to_narration": True,
            "override": str((state or {}).get("music_override", "")),
            "beat_sync": bool((getattr(project, "settings", {}) or {}).get("beat_sync_cuts", False)),
        })
        cursor += duration
    return {
        "id": uuid.uuid4().hex[:12],
        "brief_id": brief.get("id", ""),
        "sections": sections,
        "transition": "0.5-second equal-power crossfade",
        "approved": False,
        "manually_editable": True,
    }


def revise_brief_after_similarity(brief: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    """Change characteristics after a rejected candidate, not merely the random seed."""
    revised = dict(brief)
    revised["id"] = hashlib.sha256(
        f"{brief.get('id','')}:{attempt}:{brief.get('story_digest','')}".encode("utf-8")
    ).hexdigest()[:16]
    keys = ("C major", "D major", "E minor", "F major", "G major", "A minor", "B minor")
    current_key = keys.index(revised["key"]) if revised.get("key") in keys else 0
    revised["key"] = keys[(current_key + attempt * 2) % len(keys)]
    revised["tempo"] = max(48, min(120, int(revised.get("tempo", 80)) + attempt * 7))
    revised["rhythm"] = (
        "syncopated cinematic pulse" if attempt % 2 else "sparser rubato-led pulse"
    )
    revised["instrument_density"] = round(max(0.2, min(0.9,
                                                       float(revised.get("instrument_density", 0.5)) - 0.12 * attempt)), 2)
    revised["chord_progression"] = (
        ["I", "IV", "ii", "V"] if attempt % 2 else ["vi", "I", "V", "IV"]
    )
    revised["main_melody"] = "original contrasting motif with a different contour and phrase length"
    revised["prompt"] = (
        f"Original instrumental film score in {revised['key']} at {revised['tempo']} BPM. "
        f"Styles: {', '.join(revised.get('styles', ['Ethereal cinematic']))}. "
        f"Rhythm: {revised['rhythm']}. Chords: {' '.join(revised['chord_progression'])}. "
        "No vocals, no copyrighted melodies, no artist imitation."
    )
    return revised


def save_music_identity(project, brief: Dict[str, Any], arrangement: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    identity = dict(brief)
    identity["arrangement"] = arrangement or create_scene_arrangement(project, brief)
    identity["approved"] = True
    identity["approved_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    project.data["original_music"] = identity
    project.save()
    return identity


def _perceptual_fingerprint(samples: np.ndarray) -> str:
    if samples.size == 0:
        return ""
    mono = np.asarray(samples, dtype=np.float32).mean(axis=1)
    frame = max(2048, int(0.100 * audio.SR))
    fingerprints = []
    for start in range(0, max(frame, len(mono) - frame + 1), frame):
        segment = mono[start:start + frame]
        if len(segment) < frame:
            segment = np.pad(segment, (0, frame - len(segment)))
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(frame)))
        bands = np.array_split(spectrum, 16)
        sign = "".join("1" if band.max() > 0.75 * spectrum.max() else "0" for band in bands)
        fingerprints.append(sign)
    return "".join(fingerprints)


def _fingerprint_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    if size == 0:
        return 0.0
    left, right = left[:size], right[:size]
    if len(left) == 0:
        return 0.0
    return sum(a == b for a, b in zip(left, right)) / len(left)


def analyze_mastering(audio_path: Path, target_lufs: float = -14.0) -> Dict[str, Any]:
    """Technical, provider-neutral checks for loudness, peak, dynamics, balance and clipping."""
    report = analyze_audio(Path(audio_path))
    peak_headroom_db = round(-20.0 * math.log10(max(report["true_peak"], 1e-9)), 2)
    loudness = report["rms_db"]
    issues = []
    if peak_headroom_db < 1.0:
        issues.append("True-peak headroom is below 1 dB; reduce gain before export.")
    if report["clipping"]:
        issues.append("The audio contains samples at or above full scale.")
    if report["dynamic_range_db"] < 4.0:
        issues.append("Dynamic range is unusually compressed.")
    if report["harshness"] > 0.38:
        issues.append("High-frequency energy may sound harsh; reduce sparkle or apply a gentle high-shelf cut.")
    if abs(loudness - target_lufs) > 8.0:
        issues.append("Measured RMS differs substantially from the target loudness.")
    return {
        "status": "review" if issues else "passed",
        "issues": issues,
        "checks": {
            "rms_db": report["rms_db"],
            "peak_headroom_db": peak_headroom_db,
            "dynamic_range_db": report["dynamic_range_db"],
            "harshness": report["harshness"],
            "frequency_balance": report["frequency_balance"],
            "clipping": report["clipping"],
        },
        "target_lufs": target_lufs,
        "limitation": "RMS and FFT measurements are not an substitute for a full broadcast-loudness and listening pass.",
    }


def analyze_audio(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Audio file is missing.")
    samples = audio.decode(path)
    mono = samples.mean(axis=1)
    rms_db = float(20 * math.log10(max(1e-9, np.sqrt(np.mean(mono * mono)))))
    peak = float(np.max(np.abs(samples)))
    short_rms = np.array([
        np.sqrt(np.mean(chunk * chunk))
        for chunk in np.array_split(mono, min(100, mono.size))
    ])
    dynamic_range_db = float(20 * math.log10(max(short_rms.max(), 1e-9)) -
                             20 * math.log10(max(short_rms.min(), 1e-9)))
    frequencies = np.abs(np.fft.rfft(mono[:min(mono.size, audio.SR * 30)]))
    low = float(frequencies[:max(1, len(frequencies) // 20)].sum())
    high = float(frequencies[max(1, len(frequencies) * 8 // 10):].sum())
    harshness = 0.0 if frequencies.sum() <= 1e-9 else float(np.clip(high / frequencies.sum(), 0, 1))
    return {
        "audio_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "perceptual_fingerprint": _perceptual_fingerprint(samples),
        "rms_db": round(rms_db, 2),
        "true_peak": round(peak, 5),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "harshness": round(harshness, 4),
        "frequency_balance": {"low_energy": round(low, 3), "high_energy": round(high, 3)},
        "clipping": bool(peak >= 0.999),
    }


def uniqueness_db_path() -> Path:
    path = STUDIO_ROOT / "music_uniqueness.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_uniqueness_db() -> Dict[str, Any]:
    path = uniqueness_db_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("tracks"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "tracks": []}


def save_uniqueness_db(data: Dict[str, Any]) -> Path:
    path = uniqueness_db_path()
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def metadata_fingerprint(brief: Dict[str, Any]) -> Dict[str, Any]:
    chord_text = "|".join(str(item) for item in brief.get("chord_progression", []))
    rhythm_text = str(brief.get("rhythm", ""))
    instruments = "|".join(sorted(str(item) for item in brief.get("instruments", [])))
    return {
        "melodic_fingerprint": hashlib.sha256(
            f"{brief.get('main_melody','')}:{chord_text}:{brief.get('key','')}".encode("utf-8")
        ).hexdigest(),
        "chord_progression": brief.get("chord_progression", []),
        "rhythm": rhythm_text,
        "rhythm_fingerprint": hashlib.sha256(rhythm_text.encode("utf-8")).hexdigest(),
        "tempo": int(brief.get("tempo", 80)),
        "key": brief.get("key", ""),
        "instrumentation": brief.get("instruments", []),
        "instrumentation_fingerprint": hashlib.sha256(instruments.encode("utf-8")).hexdigest(),
        "arrangement": brief.get("arrangement", ""),
    }


def compare_tracks(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    checks = {}
    if left.get("audio_hash") and right.get("audio_hash"):
        checks["exact_audio"] = left["audio_hash"] == right["audio_hash"]
    checks["perceptual"] = _fingerprint_similarity(
        left.get("perceptual_fingerprint", ""), right.get("perceptual_fingerprint", "")
    )
    left_metadata = left.get("metadata", {})
    right_metadata = right.get("metadata", {})
    checks["melody"] = float(left_metadata.get("melodic_fingerprint") == right_metadata.get("melodic_fingerprint"))
    left_chords = left_metadata.get("chord_progression", [])
    right_chords = right_metadata.get("chord_progression", [])
    checks["harmony"] = float(left_chords == right_chords) if left_chords and right_chords else 0.0
    checks["rhythm"] = float(left_metadata.get("rhythm_fingerprint") == right_metadata.get("rhythm_fingerprint"))
    checks["tempo"] = float(left_metadata.get("tempo") == right_metadata.get("tempo"))
    checks["embedding"] = None
    scores = [value for key, value in checks.items()
              if isinstance(value, (int, float)) and key not in ("exact_audio", "tempo")]
    return {"checks": checks, "similarity": round(float(max(scores, default=0.0)), 4),
            "limitations": "Perceptual and metadata checks are heuristic; no musical-identity or embedding guarantee."}


def check_uniqueness(candidate: Dict[str, Any], threshold: float = 0.82) -> Dict[str, Any]:
    threshold = min(1.0, max(0.0, float(threshold)))
    database = load_uniqueness_db()
    matches = []
    for track in database["tracks"]:
        if track.get("project_id") == candidate.get("project_id"):
            continue
        comparison = compare_tracks(candidate, track)
        if (
            comparison["checks"].get("exact_audio") is True
            or comparison["similarity"] >= threshold
        ):
            failed = [
                name for name, result in comparison["checks"].items()
                if result is True or (isinstance(result, float) and result >= threshold)
            ]
            matches.append({"track_id": track.get("track_id"), "project_id": track.get("project_id"),
                            "similarity": comparison["similarity"], "failed_checks": failed,
                            "limitations": comparison["limitations"]})
    return {"approved": not matches, "threshold": threshold, "matches": matches,
            "warning": "Transparent heuristic comparison; not a mathematical uniqueness guarantee."}


def approve_track(project, brief: Dict[str, Any], audio_path: Optional[Path],
                  provider: str = "built-in-procedural",
                  model: str = "TubeForge harmonic-sequencer",
                  threshold: float = 0.82) -> Dict[str, Any]:
    metadata = metadata_fingerprint(brief)
    candidate = {
        "track_id": uuid.uuid4().hex[:16],
        "project_id": getattr(project, "id", ""),
        "provider": provider,
        "model": model,
        "metadata": metadata,
        "composition": brief,
        "creation_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "origin": "ai-generated",
    }
    if audio_path and Path(audio_path).is_file():
        candidate.update(analyze_audio(Path(audio_path)))
        candidate["audio_file"] = str(Path(audio_path))
    else:
        candidate["audio_hash"] = ""
        candidate["perceptual_fingerprint"] = ""
    uniqueness = check_uniqueness(candidate, threshold)
    if not uniqueness["approved"]:
        candidate["status"] = "rejected"
        candidate["uniqueness"] = uniqueness
        return candidate
    candidate["status"] = "approved"
    candidate["uniqueness"] = uniqueness
    candidate["license"] = PROVIDER_LICENSES.get(provider, PROVIDER_LICENSES["licensed-upload"])
    database = load_uniqueness_db()
    database["tracks"].append(candidate)
    database["tracks"] = database["tracks"][-500:]
    save_uniqueness_db(database)
    project.data.setdefault("music_history", []).append({
        "track_id": candidate["track_id"], "project_id": candidate["project_id"],
        "status": candidate["status"], "creation_date": candidate["creation_date"],
        "provider": provider, "model": model,
        "tempo": metadata["tempo"], "key": metadata["key"],
        "instrumentation": metadata["instrumentation"],
        "uniqueness": uniqueness,
    })
    project.save()
    return candidate


def generate_candidate_audio(project, brief: Dict[str, Any], out: Path,
                             ace_callback: Optional[Callable[[Path, float, str, str, int], Path]] = None,
                             seed_variant: int = 0) -> Dict[str, Any]:
    """Generate one candidate via ACE-Step when available; otherwise use the existing procedural score."""
    out = Path(out)
    duration = max(10.0, float(brief.get("duration_seconds", 120.0)))
    preview_duration = min(duration, 24.0)
    mood = "tense" if brief.get("dramatic_intensity", 0) > 0.7 else "ambient"
    seed = (_stable_seed(brief.get("id", "") + str(seed_variant))) & 0x7FFFFFFF
    cues = [(0.0, preview_duration, "calm")]
    provider = "built-in-procedural"
    model = "TubeForge harmonic-sequencer"
    try:
        if ace_callback is not None:
            generated = ace_callback(out, preview_duration, mood, brief["prompt"], seed)
            provider = "ACE-Step 1.5"
            model = "ACE-Step 1.5"
        else:
            generated = audio.build_music(out, preview_duration, mood, cues, seed=seed)
    except Exception:
        generated = audio.build_music(out, preview_duration, mood, cues, seed=seed)
    return {
        "track_id": uuid.uuid4().hex[:12],
        "path": str(generated),
        "brief": brief,
        "provider": provider,
        "model": model,
        "estimated_cost_usd": 0.0,
        "seed_variant": seed_variant,
    }
