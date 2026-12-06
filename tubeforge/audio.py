"""Audio engine: procedurally composed film score (mood-based chords, bass, arpeggios, percussion), synthesized
ambience beds and sound effects, timeline track building, and the final mix (voice-ducked music, ambience,
SFX, EBU R128 loudness normalisation). Everything is generated locally - no stock music API exists for the
configured providers, so the score is honestly labelled as a generated score."""
import hashlib
import base64
import functools
import json
import math
import re
import subprocess
import threading
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import local_ai
from .config import CACHE_DIR

SR = 44100
AUDIO_CACHE = CACHE_DIR / "audio"
SCORE_VERSION = 2
ACOUSTIC_IR_DIR = Path(__file__).resolve().parents[1] / "assets" / "acoustic_irs"
ACOUSTIC_SPACES = (
    "dry", "small_room", "large_hall", "outdoor_street", "forest", "cave", "car_interior", "phone_call",
)

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}

# root, bpm, progression of (semitones from root, quality), layers
MOODS: Dict[str, Dict] = {
    "epic": {"root": "D", "bpm": 88, "prog": [(0, "m"), (-4, "M"), (3, "M"), (-2, "M")], "arp": False,
             "perc": "taiko", "bright": 0.8},
    "dark": {"root": "C", "bpm": 66, "prog": [(0, "m"), (0, "m"), (-4, "M"), (-5, "m")], "arp": False,
             "perc": "heartbeat", "bright": 0.35},
    "uplifting": {"root": "G", "bpm": 100, "prog": [(0, "M"), (7, "M"), (9, "m"), (5, "M")], "arp": True,
                  "perc": "pop", "bright": 0.9},
    "mysterious": {"root": "A", "bpm": 76, "prog": [(0, "m"), (5, "m"), (-4, "M"), (-5, "sus")], "arp": True,
                   "perc": "ticks", "bright": 0.55},
    "emotional": {"root": "F", "bpm": 64, "prog": [(0, "M"), (9, "m"), (5, "M"), (7, "M")], "arp": True,
                  "perc": "none", "bright": 0.6},
    "tense": {"root": "E", "bpm": 118, "prog": [(0, "m"), (1, "M"), (0, "m"), (-2, "M")], "arp": True,
              "perc": "pulse", "bright": 0.5},
    "ambient": {"root": "E", "bpm": 60, "prog": [(0, "sus"), (-3, "M"), (2, "sus"), (-5, "M")], "arp": False,
                "perc": "none", "bright": 0.5},
}
CUE_LEVELS = {"calm": (0.75, 0.0), "build": (0.9, 0.55), "climax": (1.0, 1.0), "tension": (0.85, 0.7),
              "resolve": (0.8, 0.2), "silence": (0.0, 0.0), "": (0.85, 0.45)}


def suggest_acoustic_space(environment: str) -> str:
    """Map Environment Bible text to a deterministic local acoustic preset."""
    text = str(environment or "").casefold()
    rules = (
        (("phone", "call", "radio", "telephone"), "phone_call"),
        (("car", "vehicle", "cabin", "interior vehicle"), "car_interior"),
        (("cave", "cavern", "tunnel"), "cave"),
        (("forest", "woods", "jungle"), "forest"),
        (("street", "city", "urban", "alley"), "outdoor_street"),
        (("hall", "cathedral", "church", "warehouse", "arena"), "large_hall"),
        (("room", "office", "bedroom", "kitchen", "home"), "small_room"),
        (("outdoor", "outside", "beach", "field", "desert"), "dry"),
    )
    return next((preset for terms, preset in rules if any(term in text for term in terms)), "dry")


def generate_impulse_response(environment: str, cache_dir: Optional[Path] = None,
                              sample_rate: int = SR) -> Path:
    """Synthesize a small deterministic stereo IR using only NumPy and the standard library."""
    preset = str(environment or "dry").lower()
    if preset not in ACOUSTIC_SPACES:
        preset = "dry"
    root = Path(cache_dir) if cache_dir is not None else ACOUSTIC_IR_DIR
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"{preset}_{sample_rate}.wav"
    if output.is_file():
        return output
    seconds, decay, wet = {
        "dry": (0.08, 0.12, 0.0), "small_room": (0.34, 0.30, 0.32),
        "large_hall": (1.35, 0.95, 0.48), "outdoor_street": (0.48, 0.32, 0.25),
        "forest": (0.62, 0.42, 0.22), "cave": (1.55, 1.15, 0.50),
        "car_interior": (0.22, 0.20, 0.24), "phone_call": (0.12, 0.10, 0.0),
    }[preset]
    count = max(2, int(seconds * sample_rate))
    seed = int(hashlib.sha256(f"tubeforge-ir-v1:{preset}:{sample_rate}".encode("ascii")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    time_axis = np.arange(count, dtype=np.float32) / float(sample_rate)
    envelope = np.exp(-time_axis / max(0.01, decay)).astype(np.float32)
    reflections = rng.standard_normal(count).astype(np.float32) * envelope * wet
    reflections[0] += 1.0
    for delay, gain in ((0.011, 0.22), (0.019, 0.13), (0.031, 0.08)):
        index = int(delay * sample_rate)
        if index < count:
            reflections[index] += gain
    ir = np.column_stack((reflections, np.roll(reflections, int(0.0007 * sample_rate)))).astype(np.float32)
    temporary = output.with_name(f"{output.stem}.{threading.get_ident()}.tmp.wav")
    _write_pcm_wav(temporary, ir)
    temporary.replace(output)
    return output


@functools.lru_cache(maxsize=32)
def ffmpeg_has_filter(name: str) -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, check=False,
        )
    except OSError:
        return False
    return result.returncode == 0 and bool(re.search(rf"\b{re.escape(name)}\b", result.stdout))


def acoustic_filter(environment: str, afir_available: bool = True, aecho_available: bool = True,
                    eq_available: bool = True) -> str:
    preset = str(environment or "dry").lower()
    if preset not in ACOUSTIC_SPACES:
        preset = "dry"
    if afir_available and preset not in ("dry", "phone_call"):
        return "afir=dry=1:wet=0.18"
    if preset == "phone_call":
        filters = "highpass=f=300,lowpass=f=3400" if eq_available else "anull"
        return filters + (",aecho=0.8:0.88:22:0.12" if aecho_available else "")
    if preset == "dry":
        return "anull"
    return "aecho=0.8:0.88:48:0.18" if aecho_available else "anull"


def process_scene_voice(path: Path, environment: str = "dry", cache_dir: Optional[Path] = None) -> Path:
    """Cache per-scene acoustic processing and fall back when local FFmpeg lacks afir."""
    path = Path(path)
    preset = str(environment or "dry").lower()
    if preset not in ACOUSTIC_SPACES:
        preset = "dry"
    if preset == "dry":
        return path
    afir_available = ffmpeg_has_filter("afir") and preset not in ("phone_call",)
    aecho_available = ffmpeg_has_filter("aecho")
    eq_available = ffmpeg_has_filter("highpass") and ffmpeg_has_filter("lowpass")
    ir = generate_impulse_response(preset) if afir_available else None
    source_hash = _file_sha256(path)
    output_dir = Path(cache_dir) if cache_dir is not None else path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    ir_hash = _file_sha256(ir) if ir is not None else "fallback"
    key = hashlib.sha256(
        f"scene-reverb-v3:{source_hash}:{preset}:{afir_available}:{aecho_available}:"
        f"{eq_available}:{ir_hash}".encode("ascii")
    ).hexdigest()[:20]
    output = output_dir / f"voice_{key}.wav"
    if output.is_file():
        return output
    temporary = output.with_name(f"{output.stem}.{threading.get_ident()}.tmp.wav")
    if ir is not None:
        graph = f"[0:a][1:a]afir=dry=1:wet=0.18[a]"
        command = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-i", str(ir),
                   "-filter_complex", graph, "-map", "[a]", "-ar", str(SR), "-ac", "2", str(temporary)]
    else:
        command = ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-af",
                   acoustic_filter(preset, False, aecho_available, eq_available),
                   "-ar", str(SR), "-ac", "2", str(temporary)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"FFmpeg is required for scene acoustic processing: {exc}") from exc
    if result.returncode:
        temporary.unlink(missing_ok=True)
        if ir is not None:
            try:
                fallback = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-af",
                     acoustic_filter(preset, False, aecho_available, eq_available),
                     "-ar", str(SR), "-ac", "2", str(temporary)],
                    capture_output=True, text=True, check=False,
                )
            except OSError as exc:
                raise RuntimeError(f"FFmpeg fallback for scene reverb could not start: {exc}") from exc
            if fallback.returncode:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"scene reverb failed: {fallback.stderr[-400:]}")
        else:
            raise RuntimeError(f"scene acoustic processing failed: {result.stderr[-400:]}")
    temporary.replace(output)
    return output


def scene_audio_timing(scene_start: float, lead_in: float, trail_out: float, dialogue_duration: float,
                       previous_dialogue_end: Optional[float] = None) -> Tuple[float, float]:
    """Return a safe J/L-cut audio window, limiting a J-cut to the prior dialogue tail."""
    requested_lead = float(np.clip(lead_in, 0.0, 2.0))
    requested_trail = float(np.clip(trail_out, 0.0, 3.0))
    start = max(0.0, float(scene_start) - requested_lead)
    if previous_dialogue_end is not None:
        start = max(start, float(previous_dialogue_end) + 0.03)
    return start, start + max(0.0, float(dialogue_duration)) + requested_trail


def apply_stereo_pan(data: np.ndarray, pan: float) -> np.ndarray:
    audio = np.asarray(data, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("stereo pan expects a two-channel audio array")
    value = float(np.clip(pan, -1.0, 1.0))
    gains = np.sqrt(np.maximum(0.0, [1.0 - value, 1.0 + value])).astype(np.float32)
    return audio * gains[None, :]


def room_tone(seconds: float, seed: int = 0) -> np.ndarray:
    """Deterministic, very low-level stereo room tone; gain is applied by the timeline mixer."""
    count = max(0, int(float(seconds) * SR))
    rng = np.random.default_rng(int(seed) % (2 ** 32))
    return (rng.standard_normal((count, 2)).astype(np.float32) * 0.12)


def _midi_hz(semi_from_a4: float) -> float:
    return 440.0 * 2 ** (semi_from_a4 / 12.0)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _chord(root_semi: int, quality: str) -> List[int]:
    iv = {"M": [0, 4, 7, 12], "m": [0, 3, 7, 12], "sus": [0, 5, 7, 14]}.get(quality, [0, 4, 7, 12])
    return [root_semi + i for i in iv]


def _ambient_variation(seed: int) -> Tuple[str, int, List[Tuple[int, str]], float]:
    """Returns a calm, repeatable key, progression, tempo, and tone for an ambient score."""
    rng = np.random.default_rng(seed)
    roots = list(NOTE)
    progressions = [
        [(0, "sus"), (9, "m"), (5, "M"), (7, "sus")],
        [(0, "M"), (5, "M"), (9, "m"), (7, "sus")],
        [(0, "m"), (5, "M"), (3, "M"), (-2, "sus")],
        [(0, "sus"), (-5, "M"), (2, "m"), (-3, "M")],
        [(0, "M"), (2, "m"), (7, "M"), (5, "M")],
    ]
    root = roots[int(rng.integers(len(roots)))]
    progression = progressions[int(rng.integers(len(progressions)))]
    bpm = int(rng.integers(52, 70))
    brightness = float(rng.uniform(0.38, 0.62))
    return root, bpm, progression, brightness


def _mood_variation(mood: str, seed: int) -> Dict:
    """Create a stable but distinct key, tempo, and chord order for each film's mood."""
    arrangement = dict(MOODS[mood])
    rng = np.random.default_rng(seed)
    arrangement["transpose"] = int(rng.choice([-3, -2, 0, 2, 4, 5]))
    arrangement["bpm"] = max(40, arrangement["bpm"] + int(rng.integers(-4, 5)))
    progression = list(arrangement["prog"])
    if len(progression) > 1:
        offset = int(rng.integers(0, len(progression)))
        arrangement["prog"] = progression[offset:] + progression[:offset]
    arrangement["bright"] = float(np.clip(arrangement["bright"] + rng.uniform(-0.06, 0.06), 0.25, 0.95))
    return arrangement


def _spectral(x: np.ndarray, lo: float = 0.0, hi: float = 22050.0, tilt: float = 0.0) -> np.ndarray:
    """Zero-phase FFT band filter with optional spectral tilt (dB/octave) - circular, so loops stay seamless."""
    n = x.shape[0]
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = np.ones_like(f)
    if lo > 0:
        g *= 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi < SR / 2:
        g *= 1.0 / np.sqrt(1.0 + (f / hi) ** 4)
    if tilt:
        g *= (np.maximum(f, 20.0) / 1000.0) ** (tilt / 6.02)
    if x.ndim == 2:
        g = g[:, None]
    return np.fft.irfft(X * g, n=n, axis=0).astype(np.float32)


def _reverb(x: np.ndarray, seconds: float, mix: float, seed: int = 7) -> np.ndarray:
    """Circular convolution with a decaying stereo noise tail (seamless for loops)."""
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    L = min(n, int(seconds * SR))
    t = np.arange(L) / SR
    env = np.exp(-6.9 * t / seconds)
    ir = np.zeros((n, 2), dtype=np.float32)
    ir[:L, 0] = rng.standard_normal(L) * env
    ir[:L, 1] = rng.standard_normal(L) * env
    ir[:L] = _spectral(ir[:L], 120, 7000)
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-9
    wet = np.fft.irfft(np.fft.rfft(x, axis=0) * np.fft.rfft(ir, axis=0), n=n, axis=0)
    return ((1 - mix) * x + mix * wet).astype(np.float32)


def _place(buf: np.ndarray, sig: np.ndarray, start: int) -> None:
    """Adds sig into buf at start, wrapping around the end (circular loop buffer)."""
    n = buf.shape[0]
    start %= n
    end = start + sig.shape[0]
    if end <= n:
        buf[start:end] += sig
    else:
        k = n - start
        buf[start:] += sig[:k]
        rest = sig[k:]
        while rest.shape[0]:
            m = min(n, rest.shape[0])
            buf[:m] += rest[:m]
            rest = rest[m:]


def _tone(freq: float, dur: float, harmonics: Sequence[float], attack: float, release: float, detune: float = 0.0,
          decay: float = 0.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    for ch, dt in enumerate((-detune, detune)):
        f = freq * (1 + dt)
        s = np.zeros(n, dtype=np.float64)
        for h, amp in enumerate(harmonics, 1):
            if f * h > 16000:
                break
            s += amp * np.sin(2 * np.pi * f * h * t + ch * 0.7 * h)
        out[:, ch] = s
    env = np.ones(n)
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    env[:a] = np.linspace(0, 1, a) ** 2
    env[-r:] *= np.linspace(1, 0, r) ** 1.5
    if decay:
        env *= np.exp(-t / decay)
    return (out * env[:, None]).astype(np.float32)


def _norm(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    p = float(np.max(np.abs(x))) or 1.0
    return (x * (10 ** (peak_db / 20) / p)).astype(np.float32)


def _write_wav(path: Path, x: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    tmp = path.with_suffix(".tmp.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)
    return path


def compose_score(mood: str, seed: int = 1) -> Tuple[Path, Path, float]:
    """Composes a seamless loop for the mood. Returns (harmony_stem.wav, percussion_stem.wav, loop_seconds)."""
    mood = mood if mood in MOODS else "epic"
    if mood == "ambient":
        m = dict(MOODS[mood])
        root, bpm, progression, brightness = _ambient_variation(seed)
        m.update(root=root, bpm=bpm, prog=progression, bright=brightness)
        m["transpose"] = 0
    else:
        m = _mood_variation(mood, seed)
    harm_p = AUDIO_CACHE / f"score_v{SCORE_VERSION}_{mood}_{seed}_harm.wav"
    perc_p = AUDIO_CACHE / f"score_v{SCORE_VERSION}_{mood}_{seed}_perc.wav"
    beat = 60.0 / m["bpm"]
    bar = beat * 4
    chord_len = bar * 2
    total = chord_len * len(m["prog"])
    if harm_p.exists() and perc_p.exists():
        return harm_p, perc_p, total
    n = int(round(total * SR))
    rng = np.random.default_rng(seed)
    harm = np.zeros((n, 2), dtype=np.float32)
    perc = np.zeros((n, 2), dtype=np.float32)
    root = NOTE[m["root"]] - 9 - 12 + int(m.get("transpose", 0))  # semitones from A4, octave 3
    bright = m["bright"]
    pad_h = [1.0 * bright ** 0.2] + [bright ** (h * 0.5) / (h + 1) for h in range(1, 8)]
    for ci, (off, q) in enumerate(m["prog"]):
        start = int(ci * chord_len * SR)
        notes = _chord(root + off, q)
        for k, semi in enumerate(notes):
            tone = _tone(_midi_hz(semi), chord_len + 1.6, pad_h, 1.1, 1.6, detune=0.0025 + 0.001 * k)
            _place(harm, tone * (0.16 if k < 3 else 0.09), start)
        bass = _tone(_midi_hz(root + off - 12), chord_len + 0.6, [1.0, 0.35, 0.12], 0.05, 0.5)
        _place(harm, bass * 0.32, start)
        if m["arp"]:
            seq = notes + [notes[1] + 12, notes[2] + 12]
            steps = int(chord_len / (beat / 2))
            for s in range(steps):
                semi = seq[(s * 3 + ci) % len(seq)] + 12
                pl = _tone(_midi_hz(semi), beat * 1.6, [1.0, 0.25, 0.1, 0.05], 0.005, 0.3, decay=beat * 0.6)
                pan = 0.6 + 0.4 * math.sin(s * 0.9)
                pl[:, 0] *= pan
                pl[:, 1] *= 1.6 - pan
                _place(harm, pl * 0.085, int(start + s * beat / 2 * SR))
    harm = _spectral(harm, 35, 9000 + 5000 * bright)
    harm = _reverb(harm, 3.2, 0.38, seed)

    def kick(f0=110.0, f1=42.0, dur=0.6, amp=1.0):
        t = np.arange(int(dur * SR)) / SR
        f = f1 + (f0 - f1) * np.exp(-t * 18)
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = np.sin(ph) * np.exp(-t * 6.5) * amp
        return np.stack([s, s], 1).astype(np.float32)

    def noise_hit(dur=0.05, lo=4000, amp=0.3, decay=0.02):
        k = int(dur * SR)
        s = rng.standard_normal((k, 2)).astype(np.float32)
        s = _spectral(s, lo, 16000) * np.exp(-np.arange(k) / SR / decay)[:, None]
        return s * amp

    beats = int(round(total / beat))
    style = m["perc"]
    for b in range(beats):
        at = int(b * beat * SR)
        if style == "taiko":
            if b % 4 in (0, 2):
                _place(perc, kick(90, 38, 1.0, 1.0), at)
                _place(perc, noise_hit(0.25, 150, 0.25, 0.08), at)
            if b % 8 == 7:
                for s in range(4):
                    _place(perc, kick(140, 60, 0.3, 0.45), int(at + s * beat / 4 * SR))
            _place(perc, noise_hit(0.04, 6000, 0.08, 0.015), int(at + beat / 2 * SR))
        elif style == "heartbeat":
            if b % 2 == 0:
                _place(perc, kick(70, 35, 0.5, 0.9), at)
                _place(perc, kick(65, 35, 0.4, 0.6), int(at + 0.28 * SR))
        elif style == "pop":
            if b % 2 == 0:
                _place(perc, kick(120, 45, 0.45, 0.85), at)
            else:
                _place(perc, noise_hit(0.18, 1500, 0.35, 0.06), at)
            for s in range(2):
                _place(perc, noise_hit(0.05, 7000, 0.07, 0.02), int(at + (s + 0.5) * beat / 2 * SR))
        elif style == "ticks":
            if b % 4 == 0:
                _place(perc, kick(80, 40, 0.8, 0.6), at)
            _place(perc, noise_hit(0.03, 8000, 0.06, 0.01), int(at + beat * 0.75 * SR))
        elif style == "pulse":
            for s in range(4):
                semi = root - 12
                pl = _tone(_midi_hz(semi), beat / 4 * 0.9, [1, 0.5, 0.3, 0.2], 0.003, 0.03, decay=0.08)
                _place(perc, pl * 0.35, int(at + s * beat / 4 * SR))
            if b % 4 == 0:
                _place(perc, kick(100, 40, 0.6, 0.8), at)
    if style != "none":
        perc = _reverb(perc, 1.6, 0.18, seed + 1)
    _write_wav(harm_p, _norm(harm, -3.0))
    _write_wav(perc_p, _norm(perc, -3.0) if np.any(perc) else perc)
    return harm_p, perc_p, total


def ambience_loop(kind: str, seconds: float = 24.0, seed: int = 3) -> Optional[Path]:
    if kind in ("", "none", None):
        return None
    path = AUDIO_CACHE / f"amb_{kind}_{seed}.wav"
    if path.exists():
        return path
    n = int(seconds * SR)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    white = rng.standard_normal((n, 2)).astype(np.float32)

    def lfo(freqs, depth=0.5):
        # integer cycles per loop keep it seamless
        s = np.zeros(n)
        for f in freqs:
            cyc = max(1, round(f * seconds))
            s += np.sin(2 * np.pi * cyc * t / seconds + rng.random() * 6.28)
        return (1 - depth + depth * (0.5 + 0.5 * s / len(freqs)))[:, None]

    def clicks(rate, lo, amp, dur=0.012):
        out = np.zeros((n, 2), dtype=np.float32)
        for _ in range(int(rate * seconds)):
            k = int(dur * SR)
            c = rng.standard_normal((k, 2)).astype(np.float32) * np.exp(-np.arange(k) / (k / 4))[:, None]
            _place(out, c * amp * rng.random(), int(rng.random() * n))
        return _spectral(out, lo, 12000)

    if kind == "rain":
        x = _spectral(white, 500, 9000, tilt=-1.5) * 0.5 + clicks(60, 2500, 0.6)
    elif kind == "storm":
        x = _spectral(white, 400, 8000, tilt=-1.5) * 0.55 + clicks(40, 2000, 0.5)
        rumble = np.zeros((n, 2), dtype=np.float32)
        for _ in range(2):
            k = int(3.5 * SR)
            r = rng.standard_normal((k, 2)).astype(np.float32) * np.exp(-np.arange(k) / SR / 1.1)[:, None]
            _place(rumble, r, int(rng.random() * n))
        x += _spectral(rumble, 25, 180) * 3.0
    elif kind == "wind":
        x = _spectral(white, 60, 700, tilt=-3) * lfo([0.07, 0.13, 0.21], 0.8)
    elif kind == "ocean":
        x = _spectral(white, 80, 2500, tilt=-2.5) * lfo([1 / 8.0], 0.85) ** 1.5
    elif kind == "city":
        x = _spectral(white, 40, 1400, tilt=-2.5) * 0.8 * lfo([0.05, 0.11], 0.3)
        x += (np.sin(2 * np.pi * 60 * t) * 0.03)[:, None]
    elif kind == "fire":
        x = _spectral(white, 40, 500, tilt=-3) * 0.6 * lfo([0.3, 0.7], 0.4) + clicks(25, 1500, 0.9, 0.006)
    elif kind == "forest":
        x = _spectral(white, 100, 900, tilt=-3) * 0.4 * lfo([0.08, 0.15], 0.7)
        for _ in range(int(seconds * 0.6)):
            d = 0.06 + rng.random() * 0.1
            k = int(d * SR)
            tt = np.arange(k) / SR
            f0 = 2500 + rng.random() * 2500
            ch = np.sin(2 * np.pi * np.cumsum(f0 + 1200 * np.sin(tt * 40)) / SR) * np.sin(np.pi * tt / d)
            chirp = np.stack([ch, ch * rng.random()], 1).astype(np.float32) * 0.15
            for rep in range(1 + int(rng.random() * 3)):
                _place(x, chirp, int(rng.random() * n) + rep * int(0.15 * SR))
    elif kind == "space":
        drone = (np.sin(2 * np.pi * 55 * t)
                 + 0.6 * np.sin(2 * np.pi * 55.5 * t) + 0.3 * np.sin(2 * np.pi * 82.5 * t))
        x = np.stack([drone, np.roll(drone, 900)], 1).astype(np.float32) * 0.25
        x += _spectral(white, 2000, 9000) * 0.05 * lfo([0.1], 0.9)
    elif kind == "crowd":
        x = np.zeros((n, 2), dtype=np.float32)
        for f in (400, 700, 1100, 1700, 2400):
            x += _spectral(white, f * 0.8, f * 1.25) * lfo([0.3 + rng.random(), 0.9 + rng.random()], 0.7)
    else:
        return None
    x = _reverb(x.astype(np.float32), 1.2, 0.2, seed)
    _write_wav(path, _norm(x, -6.0))
    return path


def sfx(kind: str, seed: int = 5) -> Optional[Path]:
    if kind in ("", "none", None):
        return None
    path = AUDIO_CACHE / f"sfx_{kind}_{seed}.wav"
    if path.exists():
        return path
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        d = 1.0
        n = int(d * SR)
        t = np.arange(n) / SR
        w = rng.standard_normal((n, 2)).astype(np.float32)
        low, high = _spectral(w, 150, 900), _spectral(w, 1500, 7000)
        env = np.sin(np.pi * t / d) ** 2
        mixk = np.sin(np.pi * t / d)[:, None]
        x = (low * (1 - mixk) + high * mixk) * env[:, None]
        x[:, 0] *= np.linspace(1.3, 0.5, n)
        x[:, 1] *= np.linspace(0.5, 1.3, n)
    elif kind in ("impact", "boom"):
        d = 2.5 if kind == "boom" else 1.6
        n = int(d * SR)
        t = np.arange(n) / SR
        f = 35 + (90 if kind == "impact" else 60) * np.exp(-t * 8)
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (2.2 if kind == "boom" else 3.5))
        burst = rng.standard_normal((n, 2)).astype(np.float32) * np.exp(-t * 18)[:, None]
        x = np.stack([s, s], 1).astype(np.float32) + _spectral(burst, 60, 3000) * 0.6
        x = _reverb(x, 2.5, 0.3, seed)
    elif kind == "riser":
        d = 2.5
        n = int(d * SR)
        t = np.arange(n) / SR
        w = _spectral(rng.standard_normal((n, 2)).astype(np.float32), 1200, 9000)
        sweep = np.sin(2 * np.pi * np.cumsum(200 + 1000 * (t / d) ** 2) / SR)
        x = (w * 0.6 + np.stack([sweep, sweep], 1) * 0.3) * ((t / d) ** 2.2)[:, None]
    elif kind == "shimmer":
        d = 2.2
        x = np.zeros((int(d * SR), 2), dtype=np.float32)
        for i, semi in enumerate([12, 16, 19, 24, 28, 31]):
            _place(x, _tone(_midi_hz(semi), 1.6, [1, 0.2], 0.005, 0.5, 0.002, decay=0.5) * 0.25, int(i * 0.08 * SR))
        x = _reverb(x, 2.0, 0.45, seed)
    elif kind == "heartbeat":
        d = 1.2
        n = int(d * SR)
        x = np.zeros((n, 2), dtype=np.float32)
        for at, amp in ((0.0, 1.0), (0.3, 0.7)):
            k = int(0.3 * SR)
            tt = np.arange(k) / SR
            s = np.sin(2 * np.pi * np.cumsum(40 + 50 * np.exp(-tt * 30)) / SR) * np.exp(-tt * 14) * amp
            _place(x, np.stack([s, s], 1).astype(np.float32), int(at * SR))
    else:
        return None
    _write_wav(path, _norm(x.astype(np.float32), -2.0))
    return path


def decode(path: Path) -> np.ndarray:
    """Decodes any audio/video file to float32 stereo at SR."""
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"cannot decode audio {path.name}: {res.stderr.decode()[-200:]}")
    return np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2)


def _write_pcm_wav(path: Path, data: np.ndarray) -> None:
    stereo = np.asarray(data, dtype=np.float32).reshape(-1, 2)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(SR)
        pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
        output.writeframes(pcm.tobytes())


def _write_cached_wav(path: Path, data: np.ndarray, signature: str = "") -> None:
    samples = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
    digest = hashlib.sha256(f"{SR}:{signature}:{samples.shape}".encode("ascii"))
    digest.update(memoryview(samples).cast("B"))
    key = digest.hexdigest()
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if path.is_file() and sidecar.is_file():
        try:
            if sidecar.read_text(encoding="ascii").strip() == key:
                return
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.wav")
    _write_pcm_wav(temporary, samples)
    temporary.replace(path)
    side_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    side_tmp.write_text(key, encoding="ascii")
    side_tmp.replace(sidecar)


def _rms_db(data: np.ndarray, eps: float = 1e-9) -> float:
    rms = float(np.sqrt(np.mean(np.asarray(data, dtype=np.float32) ** 2) + eps))
    return 20.0 * math.log10(max(rms, eps))


def apply_speech_ducking(music: np.ndarray, voice: np.ndarray, target_db: float = -24.0,
                        attack_seconds: float = 0.150, release_seconds: float = 0.400) -> np.ndarray:
    """Apply deterministic RMS-envelope ducking, calibrated in dB relative to narration."""
    music = np.asarray(music, dtype=np.float32)
    voice = np.asarray(voice, dtype=np.float32)
    length = min(music.shape[0], voice.shape[0])
    if length <= 0:
        return music
    music, voice = music[:length], voice[:length]

    window = max(1, int(0.050 * SR))
    mono_voice = voice.mean(axis=1)
    mono_music = music.mean(axis=1)
    padded_voice = np.pad(mono_voice, (window // 2, window // 2), mode="edge")
    voice_rms = np.sqrt(np.convolve(padded_voice * padded_voice,
                                     np.ones(window, dtype=np.float32) / window, mode="same")[:length])
    padded_music = np.pad(mono_music, (window // 2, window // 2), mode="edge")
    music_rms = np.sqrt(np.convolve(padded_music * padded_music,
                                     np.ones(window, dtype=np.float32) / window, mode="same")[:length])
    rms = voice_rms
    active_floor = max(float(np.percentile(rms, 20)), 1e-5)
    active = rms > max(active_floor * 2.5, 0.003)

    target_db = float(np.clip(target_db, -26.0, -22.0))
    ratio = 10.0 ** (float(np.clip(target_db, -26.0, -22.0)) / 20.0)
    desired = np.ones(length, dtype=np.float32)
    active_indices = np.flatnonzero(active)
    if active_indices.size:
        desired[active_indices] = np.clip(
            (voice_rms[active_indices] * ratio) / np.maximum(music_rms[active_indices], 1e-9),
            0.01, 1.0,
        )

    attack = max(1, int(attack_seconds * SR))
    release = max(1, int(release_seconds * SR))
    gains = np.ones(length, dtype=np.float32)
    current = 1.0
    for index in range(length):
        target = desired[index]
        if target < current:
            alpha = 1.0 / attack
        else:
            alpha = 1.0 / release
        current += (target - current) * alpha
        gains[index] = current

    pause_boost = np.ones(length, dtype=np.float32)
    pause_frames = int(0.600 * SR)
    i = 0
    while i < length:
        if active[i]:
            i += 1
            continue
        start = i
        while i < length and not active[i]:
            i += 1
        if i - start >= pause_frames:
            pause_boost[start:i] = 10.0 ** (6.0 / 20.0)
    return (music * gains[:, None] * pause_boost[:, None]).astype(np.float32)


def apply_presence_ducking(music: np.ndarray, voice: np.ndarray, attenuation_db: float = -4.5,
                           block_seconds: float = 0.093) -> np.ndarray:
    """Reduce only music's 1–4 kHz presence band during active speech."""
    music = np.asarray(music, dtype=np.float32)
    voice = np.asarray(voice, dtype=np.float32)
    length = min(len(music), len(voice))
    if length <= 0:
        return music
    frame_size = 4096
    hop = max(512, min(frame_size // 2, int(block_seconds * SR)))
    window = np.hanning(frame_size).astype(np.float32)
    gain = 10.0 ** (float(np.clip(attenuation_db, -12.0, 0.0)) / 20.0)
    frequencies = np.fft.rfftfreq(frame_size, d=1.0 / SR)
    presence_bins = (frequencies >= 1000.0) & (frequencies <= 4000.0)
    padded_music = np.pad(music[:length], ((frame_size // 2, frame_size // 2), (0, 0)))
    padded_voice = np.pad(voice[:length], ((frame_size // 2, frame_size // 2), (0, 0)))
    output = np.zeros_like(padded_music)
    weights = np.zeros(padded_music.shape[0], dtype=np.float32)
    for start in range(0, padded_music.shape[0] - frame_size + 1, hop):
        end = start + frame_size
        segment = padded_music[start:end]
        speech = padded_voice[start:end]
        transformed = np.fft.rfft(segment * window[:, None], axis=0)
        if float(np.sqrt(np.mean(speech * speech))) >= 0.0025:
            transformed[presence_bins] *= gain
        rendered = np.fft.irfft(transformed, n=frame_size, axis=0).astype(np.float32)
        output[start:end] += rendered * window[:, None]
        weights[start:end] += window * window
    center = frame_size // 2
    weight_slice = weights[center:center + length]
    output_slice = output[center:center + length]
    valid = weight_slice > 1e-8
    result = music[:length].copy()
    result[valid] = output_slice[valid] / weight_slice[valid, None]
    return result


class Track:
    """Disk-backed stereo timeline (keeps RAM flat for long-form films)."""

    def __init__(self, path: Path, seconds: float):
        self.path = path
        self.n = int(math.ceil(seconds * SR)) + SR
        path.parent.mkdir(parents=True, exist_ok=True)
        self.buf = np.memmap(str(path.with_suffix(".f32")), dtype=np.float32, mode="w+", shape=(self.n, 2))

    def add(self, sig: np.ndarray, at: float, gain: float = 1.0, fade_in: float = 0.0, fade_out: float = 0.0) -> None:
        s = int(at * SR)
        if s >= self.n or sig.shape[0] == 0:
            return
        sig = sig[: self.n - s].astype(np.float32) * gain
        if fade_in > 0 or fade_out > 0:
            sig = sig.copy()
            fi, fo = min(sig.shape[0], int(fade_in * SR)), min(sig.shape[0], int(fade_out * SR))
            if fi:
                sig[:fi] *= np.linspace(0, 1, fi)[:, None]
            if fo:
                sig[-fo:] *= np.linspace(1, 0, fo)[:, None]
        self.buf[s: s + sig.shape[0]] += sig

    def add_loop(self, loop: np.ndarray, start: float, end: float, gain: float, fade: float = 1.0,
                 offset: float = 0.0) -> None:
        dur = max(0.0, end - start)
        if dur <= 0 or loop.shape[0] == 0:
            return
        n = int(dur * SR)
        off = int(offset * SR) % loop.shape[0]
        reps = (off + n) // loop.shape[0] + 1
        sig = np.tile(loop, (reps, 1))[off: off + n]
        self.add(sig, start, gain, fade, fade)

    def write(self, out: Path) -> Path:
        self.buf.flush()
        tmp = out.with_suffix(".tmp.wav")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            step = SR * 30
            for i in range(0, self.n, step):
                w.writeframes((np.clip(self.buf[i: i + step], -1, 1) * 32767).astype("<i2").tobytes())
        tmp.replace(out)
        del self.buf
        try:
            self.path.with_suffix(".f32").unlink()
        except OSError:
            pass
        return out


def build_music(out: Path, total: float, mood: str, cues: List[Tuple[float, float, str]], seed: int = 1,
                user_music: Optional[Path] = None) -> Path:
    """Music bed: user track (looped) or generated score with per-scene intensity cues."""
    tr = Track(out, total)
    if user_music:
        loop = decode(user_music)
        tr.add_loop(loop, 0, total, 1.0, fade=2.0)
        return tr.write(out)
    harm_p, perc_p, _ = compose_score(mood, seed)
    harm, perc = decode(harm_p), decode(perc_p)
    for st, en, cue in cues:
        hg, pg = CUE_LEVELS.get(cue, CUE_LEVELS[""])
        if hg:
            tr.add_loop(harm, st, en + 0.8, hg, fade=0.8, offset=st)
        if pg and np.any(perc):
            tr.add_loop(perc, st, en + 0.8, pg * 0.9, fade=0.8, offset=st)
    return tr.write(out)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_ace_music(out: Path, total: float, mood: str, prompt: str = "", seed: int = 1) -> Path:
    """Uses the explicitly configured loopback ACE-Step REST service and content-addresses its result."""
    if float(total) <= 0:
        raise ValueError("ACE-Step music duration must be positive.")
    generation_duration = max(10.0, min(600.0, float(total)))
    style = prompt.strip() or f"Instrumental {mood} documentary score, no vocals, no speech"
    key = hashlib.sha256(
        f"ace-step-v1:{round(total, 2)}:{generation_duration:.2f}:{mood}:{style}:{int(seed)}".encode("utf-8")
    ).hexdigest()
    cached = CACHE_DIR / "ace_step" / f"{key}.wav"
    if not cached.is_file():
        raw = cached.with_name(cached.stem + ".source.bin")
        generated = cached.with_name(cached.stem + ".generated.wav")
        try:
            local_ai.generate_audio(
                "acestep",
                {"prompt": style, "duration_seconds": int(round(generation_duration)), "instrumental": True,
                 "seed": int(seed), "model": "ACE-Step 1.5"},
                raw, timeout=max(180, min(900, total * 2)),
            )
            local_ai.normalize_audio(raw, generated)
            samples = decode(generated)
            if samples.shape[0] < SR:
                raise RuntimeError("ACE-Step returned less than one second of audio.")
            track = Track(cached, total)
            track.add_loop(samples, 0.0, total, 1.0, fade=1.0)
            track.write(cached)
        finally:
            raw.unlink(missing_ok=True)
            generated.unlink(missing_ok=True)
    return cached


MMAUDIO_MAX_DURATION = 20.0
MMAUDIO_MAX_VIDEO_BYTES = 50 * 1024 * 1024


def _prepare_mmaudio_video_segment(source: Path, output: Path, offset: float, duration: float) -> Path:
    """Create a small, silent video payload for the local sound-generation bridge."""
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{offset:.3f}", "-i", str(source),
         "-t", f"{duration:.3f}", "-map", "0:v:0",
         "-vf", "fps=12,scale=640:360:force_original_aspect_ratio=decrease,"
                "pad=640:360:(ow-iw)/2:(oh-ih)/2",
         "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32",
         "-movflags", "+faststart", str(output)],
        capture_output=True, text=True, timeout=300, check=False,
    )
    if result.returncode or not output.is_file() or output.stat().st_size == 0:
        output.unlink(missing_ok=True)
        raise RuntimeError(f"Could not prepare a bounded MMAudio video segment: {result.stderr[-300:]}")
    if output.stat().st_size > MMAUDIO_MAX_VIDEO_BYTES:
        output.unlink(missing_ok=True)
        raise ValueError("Compressed MMAudio scene segment still exceeds the 50 MiB local request limit.")
    return output


def _write_mmaudio_segments(paths: Sequence[Path], durations: Sequence[float], total: float,
                            destination: Path) -> Path:
    """Concatenate normalized Foley segments and pad short model responses to their timeline slots."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".part.wav")
    first = wave.open(str(paths[0]), "rb")
    params = first.getparams()
    first.close()
    if params.nchannels not in (1, 2) or params.sampwidth not in (1, 2, 3, 4) or params.framerate <= 0:
        raise RuntimeError("MMAudio returned an unsupported WAV format.")
    frame_bytes = params.nchannels * params.sampwidth
    with wave.open(str(temporary), "wb") as target:
        target.setnchannels(params.nchannels)
        target.setsampwidth(params.sampwidth)
        target.setframerate(params.framerate)
        for path, segment_duration in zip(paths, durations):
            target_frames = int(round(segment_duration * params.framerate))
            with wave.open(str(path), "rb") as source:
                if source.getparams()[:3] != params[:3]:
                    raise RuntimeError("MMAudio segment WAV formats do not match.")
                frames = source.readframes(target_frames)
            actual_frames = len(frames) // frame_bytes
            if actual_frames < target_frames:
                frames += b"\0" * ((target_frames - actual_frames) * frame_bytes)
            target.writeframes(frames)
        target_frames = int(round(total * params.framerate))
        if target.getnframes() < target_frames:
            target.writeframes(b"\0" * ((target_frames - target.getnframes()) * frame_bytes))
    temporary.replace(destination)
    return destination


def _copy_mmaudio_cache(cached: Path, out: Path) -> Path:
    out = Path(out)
    if out == cached:
        return cached
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_bytes(cached.read_bytes())
    temporary.replace(out)
    return out


def _generate_mmaudio_segments(prompt: str, duration: float, out: Path, seed: int,
                               video_path: Path) -> Path:
    source_hash = _file_sha256(video_path)
    key = hashlib.sha256(
        f"mmaudio-segmented-v1:{prompt.strip()}:{duration:.3f}:{int(seed)}:{source_hash}".encode("utf-8")
    ).hexdigest()
    cached = CACHE_DIR / "mmaudio" / f"{key}.wav"
    if not cached.is_file():
        cached.parent.mkdir(parents=True, exist_ok=True)
        segment_paths = []
        segment_durations = []
        with tempfile.TemporaryDirectory(prefix="mmaudio_segments_", dir=cached.parent) as temp_dir:
            work = Path(temp_dir)
            offset = 0.0
            index = 0
            while offset < duration - 1e-6:
                segment_duration = min(MMAUDIO_MAX_DURATION, duration - offset)
                segment_video = _prepare_mmaudio_video_segment(
                    video_path, work / f"video_{index:03d}.mp4", offset, segment_duration,
                )
                segment_audio = generate_mmaudio(
                    prompt, segment_duration, work / f"audio_{index:03d}.wav",
                    seed=int(seed) + index * 7919, video_path=segment_video,
                )
                segment_paths.append(segment_audio)
                segment_durations.append(segment_duration)
                offset += segment_duration
                index += 1
            _write_mmaudio_segments(segment_paths, segment_durations, duration, cached)
    return _copy_mmaudio_cache(cached, Path(out))


def generate_mmaudio(prompt: str, duration: float, out: Path, seed: int = 1,
                     video_path: Optional[Path] = None) -> Path:
    """Generate full-duration cached Foley through the loopback MMAudio bridge."""
    if not prompt.strip():
        raise ValueError("MMAudio foley prompt must not be empty.")
    requested_seconds = float(duration)
    if not math.isfinite(requested_seconds) or requested_seconds <= 0:
        raise ValueError("MMAudio foley duration must be a positive finite number.")
    video_path = Path(video_path) if video_path is not None else None
    if requested_seconds > MMAUDIO_MAX_DURATION:
        if video_path is None:
            raise ValueError(
                f"MMAudio supports at most {MMAUDIO_MAX_DURATION:g} seconds per request; "
                "a scene video is required to generate a longer synchronized stem."
            )
        if not video_path.is_file():
            raise FileNotFoundError(f"MMAudio scene clip is missing: {video_path}")
        return _generate_mmaudio_segments(
            prompt, requested_seconds, Path(out), int(seed), video_path,
        )
    seconds = max(1.0, requested_seconds)
    clip_hash = ""
    payload = {"prompt": prompt.strip(), "duration_seconds": seconds, "seed": int(seed)}
    if video_path is not None:
        if not video_path.is_file():
            raise FileNotFoundError(f"MMAudio scene clip is missing: {video_path}")
        if video_path.stat().st_size > MMAUDIO_MAX_VIDEO_BYTES:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="mmaudio_video_", dir=CACHE_DIR) as temp_dir:
                prepared = _prepare_mmaudio_video_segment(
                    video_path, Path(temp_dir) / "scene.mp4", 0.0, seconds,
                )
                return generate_mmaudio(
                    prompt, seconds, out, seed=seed, video_path=prepared,
                )
        clip_data = video_path.read_bytes()
        clip_hash = hashlib.sha256(clip_data).hexdigest()
        payload.update({
            "video_base64": base64.b64encode(clip_data).decode("ascii"),
            "video_filename": video_path.name,
            "video_sha256": clip_hash,
        })
    key = hashlib.sha256(
        f"mmaudio-v2:{prompt.strip()}:{seconds:.2f}:{int(seed)}:{clip_hash}".encode("utf-8")
    ).hexdigest()
    cached = CACHE_DIR / "mmaudio" / f"{key}.wav"
    if not cached.is_file():
        raw = cached.with_name(cached.stem + ".source.bin")
        try:
            local_ai.generate_audio(
                "mmaudio", payload, raw, timeout=600 if video_path else 300,
            )
            local_ai.normalize_audio(raw, cached)
        finally:
            raw.unlink(missing_ok=True)
    if Path(out) != cached:
        return _copy_mmaudio_cache(cached, Path(out))
    return cached


def trim_silence(path: Path, cache_dir: Path, silence_threshold_db: float = -42.0,
                 min_silence_seconds: float = 0.65, keep_silence_seconds: float = 0.28) -> Path:
    """Content-cache a lossless trim that shortens only long silent gaps."""
    path, cache_dir = Path(path), Path(cache_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    digest = hashlib.sha256(
        f"silence-v1:{silence_threshold_db}:{min_silence_seconds}:{keep_silence_seconds}:".encode("ascii")
    )
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    signature = digest.hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"trimmed_{signature[:20]}.wav"
    if output.is_file() and output.stat().st_size:
        return output
    temporary = output.with_name(output.stem + ".part.wav")
    detect = subprocess.run(
        ["ffmpeg", "-nostats", "-hide_banner", "-v", "info", "-i", str(path),
         "-af", f"silencedetect=noise={silence_threshold_db:.1f}dB:d={min_silence_seconds:.3f}",
         "-f", "null", "-"],
        capture_output=True, text=True, timeout=600,
    )
    if detect.returncode:
        raise RuntimeError(f"Silence detection failed: {detect.stderr[-400:]}")
    duration_probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    try:
        duration = float(duration_probe.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not read the voiceover duration: {duration_probe.stderr[-300:]}") from exc
    silences = []
    pending_start = None
    for line in detect.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*(-?\d+(?:\.\d+)?)", line)
        end_match = re.search(r"silence_end:\s*(-?\d+(?:\.\d+)?)", line)
        if start_match:
            pending_start = max(0.0, float(start_match.group(1)))
        if end_match and pending_start is not None:
            silences.append((pending_start, min(duration, float(end_match.group(1)))))
            pending_start = None
    if pending_start is not None:
        silences.append((pending_start, duration))

    cuts = [
        (start + keep_silence_seconds, end)
        for start, end in silences
        if end - start >= min_silence_seconds and end - start > keep_silence_seconds
    ]
    spans = []
    cursor = 0.0
    for start, end in cuts:
        start, end = max(cursor, start), min(duration, end)
        if start > cursor + 0.01:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    if duration > cursor + 0.01:
        spans.append((cursor, duration))
    if not spans:
        raise RuntimeError("Silence trimming removed the entire voiceover; check the input and threshold.")
    if len(spans) == 1 and spans[0] == (0.0, duration):
        filter_args = ["-i", str(path), "-vn", "-ar", str(SR), "-ac", "2",
                       "-c:a", "pcm_s16le", str(temporary)]
    else:
        graph = ";".join(
            f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{index}]"
            for index, (start, end) in enumerate(spans)
        )
        graph += f";{''.join(f'[a{index}]' for index in range(len(spans)))}"
        graph += f"concat=n={len(spans)}:v=0:a=1[outa]"
        filter_args = ["-i", str(path), "-filter_complex", graph, "-map", "[outa]", "-vn",
                       "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(temporary)]
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *filter_args],
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Silence trimming failed: {result.stderr[-400:]}")
    temporary.replace(output)
    return output


def detect_beats(path: Path, cache_path: Path) -> List[float]:
    """Detect beat times via librosa when installed, otherwise use a NumPy onset-envelope fallback."""
    path, cache_path = Path(path), Path(cache_path)
    source_hash = _file_sha256(path)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("source_sha256") == source_hash and isinstance(cached.get("beats"), list):
                return [float(value) for value in cached["beats"]]
        except (OSError, ValueError, TypeError):
            pass

    method = "numpy_onset"
    beats: List[float] = []
    try:
        import librosa
        samples, sample_rate = librosa.load(str(path), sr=22050, mono=True)
        _, beat_frames = librosa.beat.beat_track(y=samples, sr=sample_rate, units="frames")
        beats = [float(value) for value in librosa.frames_to_time(beat_frames, sr=sample_rate)]
        method = "librosa"
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError):
        samples = decode(path).mean(axis=1)
        hop = max(1, int(SR * 0.01))
        frames = samples[:len(samples) // hop * hop].reshape(-1, hop)
        if len(frames) > 2:
            envelope = np.sqrt(np.mean(frames * frames, axis=1))
            onset = np.maximum(0.0, np.diff(envelope, prepend=envelope[0]))
            median = float(np.median(onset))
            spread = float(np.median(np.abs(onset - median)))
            threshold = median + max(1e-5, spread * 2.5)
            candidates = np.flatnonzero(
                (onset[1:-1] >= onset[:-2]) & (onset[1:-1] > onset[2:])
                & (onset[1:-1] > threshold)
            ) + 1
            last = -int(0.25 / 0.01)
            for index in candidates:
                if index - last >= 25:
                    beats.append(float(index * 0.01))
                    last = int(index)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary.write_text(json.dumps({"source_sha256": source_hash, "method": method, "beats": beats}),
                         encoding="utf-8")
    temporary.replace(cache_path)
    return beats


def waveform_envelope(path: Path, cache_path: Path, buckets: int = 900) -> List[float]:
    """Read a WAV in bounded chunks and cache a normalized RMS envelope for timeline display."""
    path, cache_path = Path(path), Path(cache_path)
    source_hash = _file_sha256(path)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (cached.get("source_sha256") == source_hash and cached.get("buckets") == int(buckets)
                    and isinstance(cached.get("values"), list)):
                return [float(value) for value in cached["values"]]
        except (OSError, ValueError, TypeError):
            pass
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        total_frames = source.getnframes()
        bucket_frames = max(1, int(math.ceil(total_frames / max(1, buckets))))
        dtype = {1: np.uint8, 2: np.dtype("<i2"), 4: np.dtype("<i4")}.get(width)
        if dtype is None:
            raise ValueError(f"Unsupported WAV sample width for waveform: {width}")
        values = []
        for _ in range((total_frames + bucket_frames - 1) // bucket_frames):
            raw = source.readframes(bucket_frames)
            samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            if width == 1:
                samples = (samples - 128.0) / 128.0
            else:
                samples /= float(2 ** (width * 8 - 1))
            if channels > 1:
                samples = samples[:len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
            values.append(float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0)
    peak = max(values, default=0.0)
    normalized = [round(value / peak, 4) if peak > 0 else 0.0 for value in values]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary.write_text(json.dumps({"source_sha256": source_hash, "buckets": int(buckets),
                                     "values": normalized}),
                         encoding="utf-8")
    temporary.replace(cache_path)
    return normalized


def snap_beats_to_music(visual_beats: Sequence[dict], beat_times: Sequence[float],
                        tolerance: float = 0.35, min_interval: float = 0.5) -> List[dict]:
    """Move internal visual cut boundaries to nearby music beats without collapsing intervals."""
    result = [dict(item) for item in visual_beats]
    if len(result) < 2 or not beat_times:
        return result
    times = sorted(float(value) for value in beat_times)
    boundaries = [float(item["end"]) for item in result[:-1]]
    for index, boundary in enumerate(boundaries):
        candidates = [beat for beat in times if abs(beat - boundary) <= tolerance]
        if not candidates:
            continue
        lower = float(result[index]["start"]) + min_interval
        upper = float(result[index + 1]["end"]) - min_interval
        if index:
            lower = max(lower, float(result[index - 1]["end"]) + min_interval)
        nearest = min(candidates, key=lambda beat: abs(beat - boundary))
        if lower <= nearest <= upper:
            result[index]["end"] = nearest
            result[index + 1]["start"] = nearest
    return result


def mix_final(voice: Optional[Path], music: Optional[Path], fx: Optional[Path], out: Path, total: float,
              voice_vol: float = 1.0, music_vol: float = 0.35, fx_vol: float = 0.5, duck: float = 0.6,
              loudness: float = -14.0, duck_db: Optional[float] = None,
              stem_dir: Optional[Path] = None, master_out: Optional[Path] = None) -> Path:
    """Mix stems with deterministic speech-envelope ducking and EBU R128 mastering."""
    out.parent.mkdir(parents=True, exist_ok=True)
    voice_audio = decode(voice) * float(voice_vol) if voice else None
    music_audio = decode(music) * float(music_vol) if music else None
    fx_audio = decode(fx) * float(fx_vol) if fx else None
    length = max(1, int(total * SR))

    if voice_audio is not None:
        tmp_voice = out.with_suffix(".voice-clean.wav")
        _write_pcm_wav(tmp_voice, voice_audio)
        cleaned = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_voice),
             "-af", "highpass=f=80,acompressor=threshold=0.125:ratio=2.5:attack=20:release=250:makeup=1",
             "-ar", str(SR), "-ac", "2", str(out.with_suffix(".voice.wav"))],
            capture_output=True,
            check=False,
        )
        tmp_voice.unlink(missing_ok=True)
        if cleaned.returncode:
            raise RuntimeError(f"voice cleanup failed: {cleaned.stderr[-400:]}")
        voice_clean_path = out.with_suffix(".voice.wav")
        voice_audio = decode(voice_clean_path)
        voice_clean_path.unlink(missing_ok=True)

    if music_audio is not None and voice_audio is not None:
        target_db = -24.0 if duck_db is None else float(duck_db)
        if duck_db is None:
            target_db = float(np.clip(-22.0 - 4.0 * float(duck), -26.0, -22.0))
        music_audio = apply_speech_ducking(music_audio, voice_audio, target_db=target_db)
        music_audio = apply_presence_ducking(music_audio, voice_audio)

    length = max(1, int(total * SR))
    if stem_dir is not None:
        stem_dir = Path(stem_dir)
        narration = np.zeros((length, 2), dtype=np.float32)
        if voice_audio is not None:
            n = min(length, voice_audio.shape[0])
            narration[:n] = voice_audio[:n]
        _write_cached_wav(stem_dir / "narration_stem.wav", narration, "narration-v1")
        music_sfx = np.zeros((length, 2), dtype=np.float32)
        for stem in (music_audio, fx_audio):
            if stem is not None:
                n = min(length, stem.shape[0])
                music_sfx[:n] += stem[:n].astype(np.float32)
        _write_cached_wav(stem_dir / "music_sfx_stem.wav", music_sfx, "music-sfx-v1")

    stems = [stem for stem in (voice_audio, music_audio, fx_audio) if stem is not None]
    if not stems:
        raise RuntimeError("nothing to mix")
    mixed = np.zeros((length, 2), dtype=np.float32)
    for stem in stems:
        n = min(length, stem.shape[0])
        mixed[:n] += stem[:n].astype(np.float32)
    premix = out.with_suffix(".premix.wav")
    _write_pcm_wav(premix, mixed)
    def encode_mix(target: Path, target_loudness: float) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        cache_digest = hashlib.sha256(
            f"{SR}:{total:.6f}:{target_loudness:.3f}:master-v2".encode("ascii")
        )
        cache_digest.update(memoryview(mixed).cast("B"))
        cache_key = cache_digest.hexdigest()
        cache_sidecar = target.with_suffix(target.suffix + ".sha256")
        if target.is_file() and cache_sidecar.is_file():
            try:
                if cache_sidecar.read_text(encoding="ascii").strip() == cache_key:
                    return
            except OSError:
                pass
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(premix),
               "-af", f"loudnorm=I={target_loudness}:TP=-1.5:LRA=11,"
                     f"alimiter=limit=0.84:level=false,atrim=0:{total:.3f}",
               "-ar", str(SR), "-ac", "2", str(target)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"audio mix failed: {res.stderr[-400:]}")
        cache_tmp = cache_sidecar.with_suffix(cache_sidecar.suffix + ".tmp")
        cache_tmp.write_text(cache_key, encoding="ascii")
        cache_tmp.replace(cache_sidecar)

    if master_out is not None and Path(master_out) != out:
        encode_mix(Path(master_out), -14.0)
    encode_mix(out, loudness)
    premix.unlink(missing_ok=True)
    return out
