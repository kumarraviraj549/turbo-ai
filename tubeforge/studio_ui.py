"""TubeForge Cinematic AI Studio - Streamlit UI.
Pages (only the active one runs, so large projects stay responsive): Dashboard, Create, Story, Storyboard,
Timeline & Look, Audio, Render & Export, Providers. Long work runs as background jobs (jobs.MANAGER) and the live
progress panel polls them with an auto-refreshing fragment."""
import random
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image as PILImage, ImageDraw

import base64
import io
import re
from urllib.parse import urlparse
from . import advanced_features, ai_music_director, alignment, audio, batch_queue, broll_vault, cache, cinema, comfyui_bridge, config, export_presets, filmmaking, http, images, jobs, llm, localization, mla_dubbing, planner, procedural, render, thumbnail_lab, timeline_qa, tts, video, video_generation
from . import youtube_upload

_timeline_scrubber = components.declare_component(
    "tubeforge_timeline_scrubber",
    path=str(Path(__file__).with_name("timeline_component")),
)

CSS = """
<style>
:root { --tf-violet:#8B5CF6; --tf-cyan:#22D3EE; --tf-pink:#F472B6; --tf-card:rgba(15,20,35,.82); }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, rgba(139,92,246,.25), transparent 60%),
         radial-gradient(900px 500px at -10% 110%, rgba(34,211,238,.12), transparent 60%), #05070f; }
.tf-hero { padding: 26px 30px; border-radius: 22px; margin-bottom: 14px;
  background: linear-gradient(135deg, rgba(139,92,246,.20), rgba(34,211,238,.08) 60%, rgba(244,114,182,.10));
  border: 1px solid rgba(139,92,246,.35); box-shadow: 0 20px 60px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.05); }
.tf-hero h1 { font-size: 2.15rem; font-weight: 850; margin: 0; letter-spacing: -.02em;
  background: linear-gradient(90deg,#C4B5FD,#67E8F9 45%,#F9A8D4); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.tf-hero p { color:#A1A1AA; margin:.35rem 0 0 0; }
.tf-steps { display:flex; gap:6px; flex-wrap:wrap; margin: 4px 0 14px 0; }
.tf-step { flex:1 1 0; min-width:92px; padding:8px 10px; border-radius:12px; font-size:.74rem; text-align:center;
  background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); color:#71717A; }
.tf-step.done { color:#A7F3D0; border-color:rgba(16,185,129,.45); background:rgba(16,185,129,.10); }
.tf-step.now { color:#E9D5FF; border-color:rgba(139,92,246,.7); background:rgba(139,92,246,.18); }
.tf-card { background:var(--tf-card); border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:14px 16px;
  box-shadow:0 8px 30px rgba(0,0,0,.35); margin-bottom:10px; }
.tf-kpi { font-size:1.35rem; font-weight:800; color:#F4F4F5; } .tf-kpi-l { font-size:.7rem; color:#A1A1AA;
  text-transform:uppercase; letter-spacing:.09em; }
.tf-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; margin:0 4px 4px 0;
  background:rgba(139,92,246,.16); color:#DDD6FE; border:1px solid rgba(139,92,246,.35); }
.tf-pill.ok { background:rgba(16,185,129,.14); color:#6EE7B7; border-color:rgba(16,185,129,.4); }
.tf-pill.warn { background:rgba(245,158,11,.14); color:#FCD34D; border-color:rgba(245,158,11,.4); }
.tf-pill.err { background:rgba(239,68,68,.14); color:#FCA5A5; border-color:rgba(239,68,68,.4); }
.tf-log { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.74rem; color:#C4C4CC;
  background:#0A0D18; border:1px solid rgba(255,255,255,.06); border-radius:12px; padding:10px 12px;
  max-height:260px; overflow-y:auto; white-space:pre-wrap; }
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(90deg,#7C3AED,#2563EB 55%,#0891B2); border:0; border-radius:12px; font-weight:700; }
div[data-testid="stExpander"] { border-radius:14px; border:1px solid rgba(255,255,255,.08); background:rgba(12,16,30,.6); }
.tf-timeline-bar { display:flex; width:100%; height:46px; border-radius:12px; overflow:hidden; border:1px solid rgba(255,255,255,0.12); margin:12px 0; background:#070a14; box-shadow: inset 0 2px 8px rgba(0,0,0,0.5); }
.tf-timeline-seg { display:flex; flex-direction:column; align-items:center; justify-content:center; font-size:0.72rem; font-weight:700; color:#fff; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; padding:2px 4px; border-right:1px solid rgba(0,0,0,0.35); transition:all 0.15s ease-in-out; cursor:default; }
.tf-timeline-seg:hover { filter:brightness(1.25); transform:scaleY(1.05); }
.tf-badge-preview { display:inline-flex; align-items:center; gap:12px; background:rgba(15,20,35,0.85); border:1px solid rgba(139,92,246,0.35); border-radius:999px; padding:6px 18px 6px 6px; margin:6px 0; }
.tf-badge-preview img { width:38px; height:38px; border-radius:50%; object-fit:cover; border:1px solid #38bdf8; }
.tf-badge-title { font-size:0.92rem; font-weight:700; color:#f3f4f6; letter-spacing:0.02em; }
</style>
"""

PAGES = ["🏠 Dashboard", "✨ Create", "📖 Story", "🎞️ Storyboard", "🎬 Timeline & Look", "🔊 Audio",
         "🚀 Render & Export", "🌐 Localize project", "🔌 Providers"]
STEPS = ["Idea", "Story", "Characters", "Scenes", "Visuals", "Voice", "Music", "Edit", "Render", "Export"]
STATUS_ICON = {"pending": "⏳", "visual": "🖼️", "voice": "🎙️", "rendering": "🎬", "done": "✅", "error": "❌",
               "cancelled": "⏹️", "assets": "📦"}
SOURCES = {"ai_image": "AI image + camera move", "stock_video": "Stock footage (Pixabay + Pexels)",
           "original_motion": "Original AI scene + free local motion",
           "ai_video": "Hosted AI video (explicit opt-in)",
           "comfyui_local": "ComfyUI local GPU (imported workflow)",
           "comfyui_remote": "ComfyUI remote tunnel (explicit opt-in)",
           "flow_manual": "Google Flow pack + manual MP4 import",
           "upload": "My upload"}
FREE_SOURCES = ["original_motion", "ai_image", "stock_video", "ai_video",
                "comfyui_local", "comfyui_remote", "flow_manual", "upload"]
VIDEO_SOURCES = {
    "original_motion": "Built-in FFmpeg parallax",
    "depthflow_3d": "DepthFlow 3D depth parallax",
    "cutout_2d": "2D layered cutout",
    "procedural_3d_2d": "Remotion procedural 3D/2D graphics",
    "manim_math": "Manim CE safe math templates",
    "blender_3d": "Blender headless 3D flythrough",
}
DURATION_PRESETS = [
    ("⚡ 30s Short (Fast Hook)", 30.0, 4),
    ("⏱️ 1 Minute (60s Quick Story)", 60.0, 8),
    ("🎬 2 Minutes (120s YouTube Standard)", 120.0, 12),
    ("🎥 3 Minutes (180s Cinematic Deep-Dive)", 180.0, 18),
    ("📽️ 5 Minutes (300s Mini-Doc)", 300.0, 26),
    ("⚙️ Custom Duration", -1.0, 12),
]
CINEMATIC_VIDEO_PRESETS = {
    "Hollywood cinematic": ("Hollywood Blockbuster", "anamorphic highlights, rich contrast"),
    "Documentary": ("Documentary", "natural colour, observational realism"),
    "Nature documentary": ("Nature Documentary", "earthy greens, luminous natural detail"),
    "Realistic action": ("Hyper-Realistic", "crisp motion, restrained natural grade"),
    "Thriller": ("Film Noir", "cool shadows, selective highlights"),
    "Science fiction": ("Sci-Fi Cyberpunk", "cyan and magenta practical light"),
    "Historical drama": ("Historical Epic", "restrained period palette, painterly light"),
    "Fantasy": ("Epic Fantasy", "deep greens, warm golden highlights"),
    "Horror": ("Horror", "desaturated shadows, low-key contrast"),
    "Commercial": ("Luxury Commercial", "clean highlights, polished product colour"),
    "Anime": ("Anime", "expressive cel shading, vivid controlled palette"),
    "Photorealistic storytelling": ("Hyper-Realistic", "true-to-life colour and texture"),
}
BRAND_POSITIONS = ["Top-Right", "Top-Left", "Bottom-Right", "Bottom-Left", "None (Off)"]


def _brand_pos_index(val: str) -> int:
    if not val:
        return 0
    val_clean = str(val).strip().lower().replace("_", "-")
    for idx, bp in enumerate(BRAND_POSITIONS):
        if bp.lower().replace("_", "-") == val_clean or val_clean in bp.lower():
            return idx
    return 0
QUICK_IDEAS = [
    "🤖 The AI Revolution of 2050: How Sentient Machines Rebuilt Earth",
    "🌌 Mysteries of the Deep Cosmos: Beyond the Observable Universe",
    "⏳ Lost Technology of Ancient Rome: Inventions Forgotten for Centuries",
    "🩺 Anatomy of the Human Heart: A Cinematic Journey Inside Blood Flow",
    "⚔️ The Rise and Fall of the Samurai: Honor, Loyalty, and Betrayal",
]
ALLOWED_UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm", ".m4v", ".mkv", ".mp3", ".wav", ".ogg", ".m4a"}


def _display_brand_badge(channel_name: str, logo_source: Optional[Any] = None) -> None:
    logo_input = logo_source
    if hasattr(logo_source, "getvalue"):
        try:
            from PIL import Image as PILImage
            logo_input = PILImage.open(io.BytesIO(logo_source.getvalue())).convert("RGBA")
        except Exception:
            logo_input = None
    badge = render.build_circular_logo_badge(logo_input, channel_name, 56)
    buf = io.BytesIO()
    badge.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    name_display = channel_name.strip() or "TubeForge Channel"
    st.markdown(
        f"<div class='tf-badge-preview'>"
        f"<img src='data:image/png;base64,{b64}'>"
        f"<span class='tf-badge-title'>{_esc(name_display)}</span>"
        f"</div>",
        unsafe_allow_html=True
    )


# ---------------------------------------------------------------------------------------------- helpers
def _pid() -> Optional[str]:
    return st.session_state.get("tf_pid")


def _project() -> Optional[jobs.Project]:
    pid = _pid()
    return jobs.load_project(pid) if pid else None


def _reset_widgets(pid: str) -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(f"tf_{pid}_"):
            del st.session_state[k]


def _flash(msg: str, kind: str = "success") -> None:
    """Queue a message that survives the next st.rerun()."""
    st.session_state.setdefault("tf_flash", []).append((kind, msg))


def _show_flash() -> None:
    for kind, msg in st.session_state.pop("tf_flash", []):
        if kind == "error":
            st.error(msg)
        else:
            st.toast(msg)


def _scene_thumb(p: jobs.Project, sc) -> Optional[str]:
    """Best still for a scene: locked/generated image, else a cached poster frame of its video."""
    st_ = p.state(sc.id)
    img = st_.get("locked_image") or st_.get("image")
    if img and Path(img).exists():
        return img
    vid = st_.get("upload") or st_.get("ai_video") or st_.get("stock") or st_.get("clip")
    if not vid or not Path(vid).exists() or Path(vid).suffix.lower() not in (".mp4", ".mov", ".webm", ".m4v", ".mkv"):
        return img if img and Path(img).exists() else (vid if vid and Path(vid).exists() else None)
    poster = Path(vid).with_suffix(".poster.jpg")
    if not poster.exists():
        import subprocess

        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(vid), "-frames:v", "1",
                        "-vf", "scale=480:-2", str(poster)], check=False, timeout=30)
    return str(poster) if poster.exists() else None


def _running(p: Optional[jobs.Project]) -> bool:
    return bool(p and jobs.MANAGER.is_running(p.id))


def setting(p: jobs.Project, key: str, kind: str, label: str, **kw) -> Any:
    """A widget bound to a project setting (persisted immediately on change)."""
    wk = f"tf_{p.id}_{key}"
    cur = p.settings.get(key)
    disabled = kw.pop("disabled", False) or _running(p)
    if kind == "select":
        opts = list(kw.pop("options"))
        if cur not in opts:
            match = next((o for o in opts if str(o).lower() == str(cur).lower()), None)
            cur = match if match else opts[0]
        val = st.selectbox(label, opts, index=opts.index(cur), key=wk, disabled=disabled, **kw)
    elif kind == "slider":
        val = st.slider(label, value=type(kw.get("min_value", 0.0))(cur), key=wk, disabled=disabled, **kw)
    elif kind == "toggle":
        val = st.toggle(label, value=bool(cur), key=wk, disabled=disabled, **kw)
    elif kind == "number":
        val = st.number_input(label, value=type(kw.get("min_value", 0.0))(cur), key=wk, disabled=disabled, **kw)
    elif kind == "text":
        val = st.text_input(label, value=str(cur or ""), key=wk, disabled=disabled, **kw)
    else:
        raise ValueError(kind)
    if val != p.settings.get(key):
        with p.lock:
            p.settings[key] = val
            if key == "youtube_contains_synthetic_media":
                p.settings["youtube_disclosure_user_set"] = True
        p.save()
    return val


def _save_upload(p: jobs.Project, up, sub: str, name: str) -> str:
    ext = Path(up.name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        raise ValueError(f"File extension '{ext}' is not permitted.")
    if getattr(up, "size", 0) > 150 * 1024 * 1024:
        raise ValueError("Upload exceeds maximum size limit (150MB).")
    clean_sub = re.sub(r"[^A-Za-z0-9_\-/]", "", sub).strip("/")
    clean_name = re.sub(r"[^A-Za-z0-9_\-]", "", name)
    d = (p.dir / clean_sub).resolve()
    if not str(d).startswith(str(p.dir.resolve())):
        raise ValueError("Invalid upload path destination.")
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{clean_name}{ext}"
    out.write_bytes(up.getbuffer())
    return str(out)


def _fmt_time(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def _visual_qa_panel(p: jobs.Project) -> None:
    qa = p.data.get("visual_qa")
    if not qa:
        return
    status = qa.get("status", "review")
    st.markdown(f"**Local visual QA: {'✅ Passed' if status == 'passed' else '⚠️ Review recommended'}** "
                f"({qa.get('checked_scenes', 0)} stills checked)")
    if qa.get("scope"):
        st.caption(
            f"{qa['scope']}. Confidence: {float(qa.get('confidence', 0.0)):.0%}; "
            "warnings support human review and are not definitive."
        )
    for issue in qa.get("issues", []):
        st.warning(issue)
    if qa.get("video_checks"):
        with st.expander(f"Sampled video QA · {len(qa['video_checks'])} clip(s)"):
            for check in qa["video_checks"]:
                st.markdown(
                    f"**{check['scene']}** · {check.get('status', 'review')} · "
                    f"confidence {float(check.get('confidence', 0.0)):.0%}"
                )
                st.json(check.get("checks", {}))
                if check.get("note"):
                    st.caption(check["note"])
    if not qa.get("issues"):
        st.caption("No low-detail, near-duplicate, or missing recurring-character reference warnings were found.")


def _alignment_beats_panel(p: jobs.Project) -> None:
    path = p.dir / "alignment.json"
    if not path.is_file():
        return
    try:
        words = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.warning("The saved word alignment could not be read.")
        return
    beats = p.data.get("visual_beats") or alignment.dynamic_beats(words)
    if not beats:
        return
    hook = [beat for beat in beats if beat["start"] < 30.0]
    body = [beat for beat in beats if beat["start"] >= 30.0]
    max_hook = max((beat["end"] - beat["start"] for beat in hook), default=0.0)
    max_body = max((beat["end"] - beat["start"] for beat in body), default=0.0)
    st.caption(
        f"Word-aligned pacing map: {len(beats)} beats · hook max {max_hook:.1f}s / 4.5s · "
        f"body max {max_body:.1f}s / 7.0s. Transition effects are placed at these word boundaries."
    )
    with st.expander("Preview aligned visual beats"):
        st.dataframe(
            [{"Start": round(beat["start"], 2), "End": round(beat["end"], 2),
              "Duration": round(beat["end"] - beat["start"], 2), "Visual cue": beat["text"]}
             for beat in beats],
            hide_index=True, width="stretch",
        )


def _est_runtime(p: jobs.Project, plan: planner.CinematicPlan) -> float:
    total = 0.0
    for i, sc in enumerate(plan.scenes):
        st_ = p.state(sc.id)
        tr = jobs.scene_transition(p, sc)[1] if i < len(plan.scenes) - 1 else 0.0
        if st_.get("clip_len"):
            total += float(st_["clip_len"]) - tr
        else:
            words = len(" ".join([sc.narration] + [d.line for d in sc.dialogue]).split())
            total += max(sc.duration, words / planner.WORDS_PER_SEC + jobs.LEAD_IN + jobs.TAIL)
    return total


def _workflow_state(p: Optional[jobs.Project]) -> List[str]:
    if not p:
        return ["now"] + [""] * 9
    plan = p.plan
    states = [s for s in (p.data.get("scene_state") or {}).values()]
    has_plan = bool(plan and plan.scenes)
    done = [
        bool(p.data.get("idea")),
        has_plan,
        has_plan and bool(plan.characters),
        has_plan,
        has_plan and states and all(s.get("image") or s.get("stock") or s.get("upload") or s.get("ai_video")
                                    for s in states),
        has_plan and states and all(s.get("voice_parts") is not None for s in states),
        bool((p.data.get("outputs") or {}).get("video")),
        bool((p.data.get("outputs") or {}).get("video")),
        bool((p.data.get("outputs") or {}).get("video")),
        bool((p.data.get("outputs") or {}).get("video")),
    ]
    out, now_set = [], False
    for d in done:
        if d:
            out.append("done")
        elif not now_set:
            out.append("now")
            now_set = True
        else:
            out.append("")
    return out


def _stepper(p: Optional[jobs.Project]) -> None:
    cls = _workflow_state(p)
    st.markdown("<div class='tf-steps'>" + "".join(
        f"<div class='tf-step {c}'>{'✓ ' if c == 'done' else ''}{i + 1}. {n}</div>"
        for i, (n, c) in enumerate(zip(STEPS, cls))) + "</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------- live job panel
def _live_panel(pid: str) -> None:
    p = jobs.load_project(pid)
    if not p:
        return
    running = jobs.MANAGER.is_running(pid)
    flag = f"tf_was_running_{pid}"
    if running:
        st.session_state[flag] = True

    def body():
        p2 = jobs.load_project(pid)
        job = p2.data.get("job") or {}
        is_run = jobs.MANAGER.is_running(pid)
        if not is_run and st.session_state.get(flag):
            st.session_state[flag] = False
            _reset_widgets(pid)
            st.rerun(scope="app")
        status = job.get("status", "idle")
        if status == "idle":
            return
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            kind = {"plan": "Story & plan", "render": "Film render", "full": "One-click film", "assets": "Assets",
                    "scene": "Scene render", "export": "Platform exports", "image": "Images", "variations": "Variations",
                    "character": "Character reference", "localization_translation": "Translation draft",
                    "localized_audio": "Localized speech and subtitles"}.get(job.get("kind"), "Job")
            icon = {"running": "⚙️", "done": "✅", "error": "❌", "cancelled": "⏹️", "interrupted": "⏸️"}.get(status, "•")
            c1.markdown(f"**{icon} {kind} · {status}** — {job.get('stage', '')}")
            if is_run:
                if c2.button("⏹ Cancel", key=f"tf_cancel_{pid}", width="stretch"):
                    jobs.MANAGER.cancel(pid)
                    st.toast("Cancelling after the current step…")
            elif status in ("interrupted", "cancelled", "error") and job.get("kind") == "export":
                if c2.button("▶ Resume", key=f"tf_resume_{pid}", width="stretch", type="primary"):
                    queue = p2.data.get("export_queue") or {}
                    jobs.MANAGER.start_export_presets(
                        p2, queue.get("preset_ids") or [], queue.get("fit") or "crop",
                    )
                    st.session_state[flag] = True
                    st.rerun(scope="app")
            elif status in ("interrupted", "cancelled", "error") and job.get("kind") == "localization_translation":
                if c2.button("▶ Resume", key=f"tf_resume_{pid}", width="stretch", type="primary"):
                    localization.start_translation_job(
                        p2,
                        (p2.data.get("localization") or {}).get("translation_request", {}).get("glossary") or [],
                        (p2.data.get("localization") or {}).get("translation_request", {}).get("route") or "free",
                        bool((p2.data.get("localization") or {}).get("translation_request", {}).get("paid_approved")),
                    )
                    st.session_state[flag] = True
                    st.rerun(scope="app")
            elif status in ("interrupted", "cancelled", "error") and job.get("kind") == "localized_audio":
                if c2.button("▶ Resume", key=f"tf_resume_{pid}", width="stretch", type="primary"):
                    jobs.MANAGER.start_task(p2, "localized_audio", localization.generate_localized_audio)
                    st.session_state[flag] = True
                    st.rerun(scope="app")
            elif status in ("interrupted", "cancelled", "error") and p2.plan:
                if c2.button("▶ Resume", key=f"tf_resume_{pid}", width="stretch", type="primary"):
                    jobs.MANAGER.start_render(p2)
                    st.session_state[flag] = True
                    st.rerun(scope="app")
            st.progress(min(1.0, float(job.get("progress") or 0)))
            if job.get("error"):
                st.error(job["error"])
            plan = p2.plan
            if plan and job.get("kind") in ("render", "full", "assets", "scene") and is_run:
                cells = []
                for i, sc in enumerate(plan.scenes):
                    s = p2.state(sc.id)
                    stt = s.get("status", "pending")
                    pr = int(100 * float(s.get("progress") or 0))
                    cells.append(f"<span class='tf-pill {'ok' if stt == 'done' else 'err' if stt == 'error' else ''}'>"
                                 f"{STATUS_ICON.get(stt, '•')} {i + 1}{'' if stt in ('done', 'pending') else f' {pr}%'}</span>")
                st.markdown("".join(cells), unsafe_allow_html=True)
            logs = (p2.data.get("logs") or [])[-14:]
            if logs:
                with st.expander("Live log", expanded=is_run):
                    st.markdown("<div class='tf-log'>" + "<br>".join(_esc(x) for x in reversed(logs)) + "</div>",
                                unsafe_allow_html=True)

    st.fragment(body, run_every=2.0 if running else None)()


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------------------------------------------------- pages
def page_dashboard() -> None:
    projects = jobs.list_projects()
    c1, c2, c3, c4 = st.columns(4)
    usage = cache.usage_today()
    for col, lab, val in ((c1, "Projects", len(projects)),
                          (c2, "Finished films", sum(1 for x in projects if x["final"])),
                          (c3, "LLM backends", len(llm.available_backends())),
                          (c4, "CF neurons today", f"{usage.get('cloudflare_neurons', 0):.0f}/{cache.CLOUDFLARE_FREE_NEURONS}")):
        col.markdown(f"<div class='tf-card'><div class='tf-kpi-l'>{lab}</div><div class='tf-kpi'>{val}</div></div>",
                     unsafe_allow_html=True)
    if st.button("➕ New cinematic project", type="primary"):
        st.session_state["tf_pid"] = None
        st.session_state["tf_nav_next"] = "✨ Create"
        st.rerun()
    _batch_queue_panel(projects)
    _broll_vault_panel()
    if not projects:
        st.info("No projects yet. Go to **✨ Create**, describe your idea and let the AI direct your film.")
        return
    st.markdown("#### Your projects")
    by_source = {}
    source_projects = []
    for item in projects:
        parent_id = item.get("source_project_id")
        if parent_id:
            by_source.setdefault(parent_id, []).append(item)
        else:
            source_projects.append(item)
    cols = st.columns(3)
    for i, pr in enumerate(source_projects[:30]):
        with cols[i % 3]:
            with st.container(border=True):
                if pr["thumb"] and Path(pr["thumb"]).exists():
                    st.image(pr["thumb"], width="stretch")
                st.markdown(f"**{_esc(pr['title'] or 'Untitled')}**")
                st.caption(f"{pr['scenes']} scenes · {pr['status']} · "
                           f"{time.strftime('%d %b %H:%M', time.localtime(pr['updated']))}")
                b1, b2, b3 = st.columns(3)
                if b1.button("Open", key=f"tf_open_{pr['id']}", width="stretch", type="primary"):
                    st.session_state["tf_pid"] = pr["id"]
                    st.session_state["tf_nav_next"] = "🎞️ Storyboard" if pr["scenes"] else "✨ Create"
                    st.rerun()
                if b2.button("Duplicate", key=f"tf_dup_{pr['id']}", width="stretch"):
                    np_ = jobs.duplicate_project(pr["id"])
                    st.session_state["tf_pid"] = np_.id
                    st.rerun()
                if b3.button("Delete", key=f"tf_del_{pr['id']}", width="stretch",
                             disabled=jobs.MANAGER.is_running(pr["id"])):
                    st.session_state["tf_confirm_del"] = pr["id"]
                if st.session_state.get("tf_confirm_del") == pr["id"]:
                    st.warning("Delete this project and all its files?")
                    y, n = st.columns(2)
                    if y.button("Yes, delete", key=f"tf_dely_{pr['id']}", type="primary"):
                        jobs.delete_project(pr["id"])
                        if _pid() == pr["id"]:
                            st.session_state["tf_pid"] = None
                        st.session_state.pop("tf_confirm_del", None)
                        st.rerun()
                    if n.button("Cancel", key=f"tf_deln_{pr['id']}"):
                        st.session_state.pop("tf_confirm_del", None)
                        st.rerun()
                for child in sorted(by_source.get(pr["id"], []), key=lambda item: -item["updated"]):
                    st.caption(f"Localized · {child.get('target_language') or 'Unknown language'} · {child['status']}")
                    if st.button(
                        f"Open {child.get('target_language') or 'localized'} variant",
                        key=f"tf_open_localized_{child['id']}", width="stretch",
                    ):
                        st.session_state["tf_pid"] = child["id"]
                        st.session_state["tf_nav_next"] = "🌐 Localize project"
                        st.rerun()
                with st.expander("🌐 Localize this finished project", expanded=False):
                    target_language = st.selectbox(
                        "Target language", [
                            language for language in localization.LOCALIZATION_LANGUAGES
                            if language != pr.get("source_language", "English")
                        ],
                        key=f"tf_localize_language_{pr['id']}",
                        disabled=not pr.get("final") or jobs.MANAGER.is_running(pr["id"]),
                    )
                    include_source = st.checkbox(
                        "Include source-language subtitles in the variant",
                        key=f"tf_localize_source_subtitles_{pr['id']}",
                        disabled=not pr.get("final"),
                    )
                    if st.button(
                        "Create linked localization variant",
                        key=f"tf_localize_create_{pr['id']}",
                        disabled=not pr.get("final") or jobs.MANAGER.is_running(pr["id"]),
                    ):
                        try:
                            child = localization.create_localized_project(
                                pr["id"], target_language, include_source,
                            )
                            st.session_state["tf_pid"] = child.id
                            st.session_state["tf_nav_next"] = "🌐 Localize project"
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not create localized project: {exc}")


def _batch_queue_panel(projects: List[dict]) -> None:
    with st.expander("🌙 Nightly Batch Render Queue", expanded=False):
        try:
            queue_items = batch_queue.snapshot()
        except Exception as exc:
            queue_items = []
            st.error(f"Could not read the batch queue: {exc}")
        project_options = {}
        for item in projects:
            project = jobs.load_project(item["id"])
            if project and project.plan:
                bible = jobs.ensure_visual_bible(project)
                if not bible.get("required") or bible.get("approved"):
                    project_options[item["id"]] = f"{item['title'][:60]} · {item['id']}"
        selected = st.multiselect(
            "Approved projects to queue", list(project_options),
            format_func=lambda project_id: project_options[project_id],
            key="tf_batch_selected",
        )
        upload_private = st.checkbox(
            "Upload completed videos as private YouTube drafts (requires existing OAuth authorization)",
            key="tf_batch_private_upload",
        )
        add_col, start_col, pause_col, clear_col = st.columns(4)
        if add_col.button("Add to queue", disabled=not selected):
            try:
                added = batch_queue.add_projects(selected, selected if upload_private else [])
                st.success(f"Added {len(added)} project(s) to the queue.")
            except Exception as exc:
                st.error(f"Could not queue project: {exc}")
        if start_col.button("Start / Resume", disabled=not queue_items):
            if batch_queue.start():
                st.success("Batch queue started. Projects render sequentially.")
            else:
                st.info("No pending projects, or the queue is already running.")
        if pause_col.button("Pause after current render"):
            batch_queue.pause()
            st.info("The active render will finish; the next queued project will remain pending.")
        if clear_col.button("Clear finished"):
            st.caption(f"Removed {batch_queue.clear_finished()} finished queue item(s).")
        try:
            items = batch_queue.snapshot()
            if items:
                st.dataframe(
                    [{"Project": item.get("title"), "Status": item.get("status"),
                      "Private upload": "yes" if item.get("upload_private") else "no",
                      "Message": item.get("message", "")}
                     for item in items],
                    hide_index=True, width="stretch",
                )
                for item in items:
                    if item.get("webhook_error"):
                        st.warning(f"{item.get('title')}: {item['webhook_error']}")
            else:
                st.caption("Queue is empty. Optional HTTPS completion notification is read from "
                           "TUBEFORGE_BATCH_WEBHOOK_URL in the local .env file.")
        except Exception as exc:
            st.error(f"Could not refresh the batch queue: {exc}")


def _broll_vault_panel() -> None:
    with st.expander("📚 Local B-Roll Vault", expanded=False):
        st.caption("Add licensed local clips, images, icons, or past renders. Matching local assets are searched before "
                   "Pexels/Pixabay; nothing in this vault is uploaded to a provider.")
        st.caption("Search backend: " + broll_vault.semantic_status())
        uploads = st.file_uploader(
            "Index local media", type=sorted(ext.lstrip(".") for ext in broll_vault.ALLOWED_EXTENSIONS),
            accept_multiple_files=True, key="tf_vault_upload",
        )
        tags = st.text_input("Optional tags (comma-separated)", key="tf_vault_tags")
        if uploads and st.button("Add media to vault", key="tf_vault_add"):
            try:
                tag_values = [value.strip() for value in tags.split(",") if value.strip()]
                paths = [broll_vault.store_upload(upload.name, upload.getvalue(), tag_values)
                         for upload in uploads]
                st.success(f"Indexed {len(paths)} local asset(s).")
            except Exception as exc:
                st.error(f"Could not add media to the local vault: {exc}")
        query = st.text_input("Search local vault", key="tf_vault_query")
        if query.strip():
            try:
                results = broll_vault.search(query, limit=8)
                if results:
                    st.dataframe(
                        [{"Asset": item["name"], "Type": item["kind"], "Tags": ", ".join(item.get("tags", []))}
                         for item in results],
                        hide_index=True, width="stretch",
                    )
                else:
                    st.caption("No local matches. Stock search can still use configured providers.")
            except Exception as exc:
                st.error(f"Local vault search failed: {exc}")


def page_create() -> None:
    p = _project()
    running = _running(p)
    saved_bp = config.load_brand_prefs()

    st.markdown("# Create a video")
    st.caption("Start with a topic. TubeForge will plan the story, visuals, narration, soundtrack and export.")
    production_modes = {
        "youtube_narrated": "YouTube narrated (existing workflow)",
        "cinema_screenplay": "Cinema screenplay (dialogue + multi-shot coverage)",
    }
    current_mode = str((p.settings if p else {}).get(
        "production_mode", st.session_state.get("tf_production_mode_new", "youtube_narrated")
    ))
    mode_key = f"tf_production_mode_{p.id if p else 'new'}"
    production_mode = st.selectbox(
        "Production mode", list(production_modes),
        index=list(production_modes).index(current_mode)
        if current_mode in production_modes else 0,
        format_func=lambda value: production_modes[value],
        key=mode_key, disabled=running,
        help="Cinema Screenplay plans playable action and dialogue, then splits dramatic beats into coverage shots.",
    )
    if p and p.settings.get("production_mode", "youtube_narrated") != production_mode:
        p.settings["production_mode"] = production_mode
        p.save()
    elif not p:
        st.session_state["tf_production_mode_new"] = production_mode
    with st.container(border=True):
        beginner_idea_key = f"tf_beginner_idea_{_pid() or 'new'}"
        if beginner_idea_key not in st.session_state:
            st.session_state[beginner_idea_key] = p.data["idea"] if p else ""
        beginner_topic = st.text_area(
            "What is your video about?",
            placeholder="For example: How the first cities changed human history",
            height=85, key=beginner_idea_key, disabled=running,
        )
        quick_a, quick_b, quick_c = st.columns(3)
        video_kind = quick_a.selectbox(
            "Video type", ["Cinematic documentary", "Storytelling", "Educational", "Movie trailer", "YouTube Short"],
            key="tf_beginner_kind", disabled=running,
        )
        target_label = quick_b.selectbox(
            "Length", ["30 seconds", "1 minute", "2 minutes", "3 minutes", "5 minutes"],
            index=2, key="tf_beginner_length", disabled=running,
        )
        language = quick_c.selectbox(
            "Language", list(tts.EDGE_VOICES), key="tf_beginner_language", disabled=running,
        )
        if st.button("🎬 CREATE MY CINEMATIC VIDEO", type="primary",
                     disabled=running or not beginner_topic.strip(), key="tf_beginner_create"):
            duration = {"30 seconds": 30, "1 minute": 60, "2 minutes": 120,
                        "3 minutes": 180, "5 minutes": 300}[target_label]
            short = video_kind == "YouTube Short"
            style = ("Documentary" if video_kind in ("Cinematic documentary", "Educational") else
                     "Hollywood Blockbuster")
            aspect = "9:16 Vertical (Shorts/Reels/TikTok)" if short else "16:9 Landscape (YouTube)"
            count = max(3, min(50, round(duration / (4.0 if short else 7.0))))
            voice_engine = "kokoro" if language == "English" else (
                "sarvam" if language == "Hindi" and config.sarvam_key() else "edge"
            )
            voice_options = tts.voice_options(language, voice_engine)
            project = jobs.create_project(beginner_topic.strip(), {
                "style": style, "scene_count": count, "scene_duration": duration / count,
                "target_duration": duration, "aspect": aspect, "language": language,
                "voice_engine": voice_engine, "voice": voice_options[0][0] if voice_options else "",
                "default_source": "original_motion", "image_engine": "auto",
                "production_mode": production_mode,
                "allow_paid": False, "allow_stock": False, "allow_paid_video": False,
                "shorts_teaser": not short, "video_kind": video_kind,
                "tone": {"Cinematic documentary": "cinematic, factual, immersive",
                         "Storytelling": "emotional, character-led, dramatic",
                         "Educational": "clear, engaging, accurate, easy to follow",
                         "Movie trailer": "high-stakes, suspenseful, escalating trailer beats",
                         "YouTube Short": "immediate hook, fast-paced, concise, vertical-first"}[video_kind],
            })
            director_notes = (
                f"Production format: {video_kind}. Keep the story, scene choices, pacing and edit appropriate to this format. "
                f"Target runtime is {duration} seconds. For a YouTube Short, use a vertical-first composition and an immediate hook."
            )
            started = jobs.MANAGER.start_full(
                project, extra=director_notes, auto_settings=True,
                preserve_auto_settings=["style", "aspect", "target_duration", "scene_count", "scene_duration",
                                        "language", "voice_engine", "voice", "video_kind", "tone", "production_mode"],
            )
            if not started:
                st.error("A job is already running for this project. Open its Render page to check progress.")
                return
            st.session_state["tf_pid"] = project.id
            st.session_state[f"tf_was_running_{project.id}"] = True
            st.session_state["tf_nav_next"] = "🚀 Render & Export"
            st.rerun()
    with st.expander("Professional creation controls", expanded=False):
        st.caption("Open the detailed story, duration, branding, format and direction controls.")
        if st.button("Open professional controls", key="tf_open_professional_create"):
            st.session_state["tf_show_professional_create"] = True
            st.rerun()
    if not st.session_state.get("tf_show_professional_create", False):
        return
    if st.button("← Back to simple creation", key="tf_back_beginner_create"):
        st.session_state["tf_show_professional_create"] = False
        st.rerun()

    st.markdown("#### 1 · Your Idea & Story")
    idea_key = f"tf_idea_{_pid()}"
    if idea_key not in st.session_state:
        st.session_state[idea_key] = p.data["idea"] if p else ""

    st.caption("Quick inspiration: click any topic to instantly load it")
    cols_idea = st.columns(len(QUICK_IDEAS))
    for i, q_idea in enumerate(QUICK_IDEAS):
        short_label = q_idea.split(":")[0] if ":" in q_idea else q_idea[:22]
        if cols_idea[i].button(short_label, key=f"tf_qidea_{i}", disabled=running):
            st.session_state[idea_key] = q_idea
            st.rerun()

    idea = st.text_area("Describe the film you want", height=105,
                        placeholder="e.g. A futuristic city where humans and AI live together, discovering an ancient energy source beneath the neon streets",
                        key=idea_key, disabled=running)
    with st.expander("📜 I already have a script or director notes (optional)", expanded=False):
        script_label = ("Paste a Fountain screenplay (INT./EXT. headings, action, CHARACTER cues and dialogue)"
                        if production_mode == "cinema_screenplay"
                        else "Paste a narration script: the AI keeps your words and directs the visuals")
        script = st.text_area(script_label, height=140,
                              key=f"tf_script_{_pid()}", disabled=running)
        extra = st.text_area("Extra director notes (optional)", height=70, key=f"tf_extra_{_pid()}",
                             placeholder="e.g. end on a hopeful sunrise, include a chase scene, dramatic lighting", disabled=running)
        research_notes = st.text_area(
            "Research notes and source links (optional)",
            value=str((p.settings if p else {}).get("research_notes", "")),
            height=110,
            key=f"tf_research_{_pid()}",
            placeholder="Paste verified facts and the URLs/titles they came from. The planner will be told not to invent citations.",
            disabled=running,
        )
        st.caption("Import an article or transcript to extract source-bounded facts and statistics.")
        import_url = st.text_input("Article URL (optional)", key=f"tf_import_url_{_pid()}")
        import_text = st.text_area("Or paste article / transcript text", height=90,
                                   key=f"tf_import_text_{_pid()}", disabled=running)
        if st.button("Import source facts", key=f"tf_import_source_{_pid()}", disabled=running):
            try:
                source_text = jobs.fetch_article_text(import_url.strip()) if import_url.strip() else import_text.strip()
                if not source_text:
                    raise ValueError("Paste article or transcript text, or provide an article URL.")
                source_label = import_url.strip() or "User-provided transcript"
                extracted = planner.extract_verified_facts(source_text, source_label)
                fact_text = "Imported source facts:\n" + "\n".join(
                    f"- {fact['statement']} [Source: {fact['citation']}]"
                    for fact in extracted.get("facts", [])
                )
                if extracted.get("key_statistics"):
                    fact_text += "\nKey statistics:\n" + json.dumps(
                        extracted["key_statistics"], ensure_ascii=False
                    )
                st.session_state[f"tf_imported_research_{_pid() or 'new'}"] = fact_text
                _flash(f"Imported {len(extracted.get('facts', []))} source-grounded facts")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Source import failed: {exc}")
        imported_research = st.session_state.get(f"tf_imported_research_{_pid() or 'new'}", "")

    if not p:
        st.markdown("#### 2 · Target Duration & Timeline Pacing")
        st.caption("Choose your desired total runtime (e.g. 1-minute, 2-minute, 3-minute video). Scene pacing and word count automatically adapt.")
        
        d_col1, d_col2, d_col3 = st.columns([2, 1, 1])
        dur_preset_names = [d[0] for d in DURATION_PRESETS]
        chosen_preset = d_col1.selectbox("Target Video Duration", dur_preset_names, index=2, key="tf_new_dur_preset")
        
        preset_info = next(d for d in DURATION_PRESETS if d[0] == chosen_preset)
        if preset_info[1] > 0:
            target_sec = preset_info[1]
            rec_scenes = preset_info[2]
        else:
            c_m = d_col2.number_input("Minutes", min_value=0, max_value=60, value=2, step=1, key="tf_new_cust_m")
            c_s = d_col3.number_input("Seconds", min_value=0, max_value=59, value=30, step=5, key="tf_new_cust_s")
            target_sec = max(10.0, float(c_m * 60 + c_s))
            rec_scenes = max(2, min(250, int(round(target_sec / 9.0))))
        
        t_c1, t_c2 = st.columns(2)
        n = t_c1.slider("Scene Count (Timeline Cuts)", min_value=1, max_value=250, value=rec_scenes, key="tf_new_n")
        calc_dur = max(2.5, min(30.0, round(target_sec / max(1, n), 1)))
        dur = t_c2.slider("Seconds per Scene (Pacing)", min_value=2.0, max_value=30.0, value=calc_dur, step=0.5, key="tf_new_dur")
        
        target_words = int(target_sec * 2.35)
        words_per_scene = max(12, int(target_words / max(1, n)))
        st.markdown(
            f"<div class='tf-card' style='display:flex; justify-content:space-around; align-items:center; text-align:center; padding:12px; margin-bottom:12px;'>"
            f"<div><div class='tf-kpi-l'>Target Runtime</div><div class='tf-kpi' style='color:#38BDF8;'>{_fmt_time(target_sec)}</div></div>"
            f"<div><div class='tf-kpi-l'>Timeline Scenes</div><div class='tf-kpi'>{n} cuts</div></div>"
            f"<div><div class='tf-kpi-l'>Pacing / Scene</div><div class='tf-kpi'>{dur:.1f}s</div></div>"
            f"<div><div class='tf-kpi-l'>Script Target</div><div class='tf-kpi'>{target_words} words <span style='font-size:0.8rem; color:#A1A1AA;'>(~{words_per_scene}/scene)</span></div></div>"
            f"</div>",
            unsafe_allow_html=True
        )

        st.markdown("#### 3 · Channel Branding & Watermark")
        st.caption("Configure your YouTube channel branding. Broadcast glassmorphic watermark and channel mentions are applied automatically.")
        b_c1, b_c2, b_c3 = st.columns([2, 1, 1])
        channel_name = b_c1.text_input("Channel Name", value=saved_bp.get("channel_name", ""),
                                       placeholder="e.g. theMedNurses, CyberCinema, TechForge", key="tf_new_channel_name")
        brand_pos = b_c2.selectbox("Watermark Position", BRAND_POSITIONS,
                                   index=_brand_pos_index(saved_bp.get("brand_position", "Top-Right")), key="tf_new_brand_pos")
        logo_up = b_c3.file_uploader("Upload Channel Logo (.png / .jpg)", type=["png", "jpg", "jpeg", "webp"], key="tf_new_logo_up",
                                     help="Square PNG/JPG logo. Transparent PNG recommended.")

        b_c4, b_c5 = st.columns(2)
        voice_branding = b_c4.toggle("🎙️ AI Mentions Channel Name in Voice (Intro & Outro CTA)",
                                     value=saved_bp.get("voice_branding", True), key="tf_new_voice_branding",
                                     help="Scene 1 welcomes viewers to your channel; the final scene asks viewers to subscribe.")
        brand_overlay = b_c5.toggle("🏷️ Burn Glassmorphic Channel Watermark on Video",
                                    value=True, key="tf_new_brand_overlay",
                                    help="Non-intrusive broadcast channel badge overlay in the chosen corner.")

        preview_logo = logo_up if logo_up is not None else saved_bp.get("channel_logo_path")
        if channel_name.strip() or preview_logo:
            _display_brand_badge(channel_name, preview_logo)

        st.markdown("#### 4 · Format & Direction")
        c1, c2, c3 = st.columns(3)
        aspect = c1.selectbox("Format", list(cinema.ASPECTS), index=0, key="tf_new_aspect")
        style = c2.selectbox("Visual style", list(cinema.STYLES), key="tf_new_style")
        lang = c3.selectbox("Language", list(tts.EDGE_VOICES), key="tf_new_lang")
        
        c4, c5 = st.columns(2)
        default_src = c4.selectbox("Default visual source", FREE_SOURCES,
                                   format_func=lambda k: SOURCES[k], key="tf_new_src")
        auto = c5.toggle("🪄 Auto Cinematic Mode: let the AI choose style, pacing, look and music",
                         value=True, key="tf_new_auto",
                         help="When on, the AI fine-tunes camera moves, lighting, color grading and atmosphere for your idea.")
        
        b1, b2 = st.columns(2)
        go_plan = b1.button("📝 Generate story & scene plan", width="stretch", disabled=not idea.strip())
        go_full = b2.button("🎬 Generate the full film automatically", type="primary", width="stretch",
                            disabled=not idea.strip())
        last = st.session_state.get("tf_last_create")
        if (go_plan or go_full) and last and last[0] == idea.strip() and time.time() - last[1] < 15:
            go_plan = go_full = False  # double-click: the project was already created a moment ago
        if go_plan or go_full:
            st.session_state["tf_last_create"] = (idea.strip(), time.time())
            voice_engine = "kokoro" if lang == "English" else (
                "sarvam" if lang == "Hindi" and config.sarvam_key() else "edge"
            )
            voice = tts.voice_options(lang, voice_engine)[0][0]
            combined_research = "\n\n".join(part for part in (research_notes.strip(), imported_research) if part)
            pr = jobs.create_project(idea.strip(), {
                "production_mode": production_mode,
                "style": style, "scene_count": n, "scene_duration": float(dur),
                "target_duration": float(target_sec),
                "aspect": aspect, "language": lang, "voice": voice, "voice_engine": voice_engine,
                "channel_name": channel_name.strip(),
                "brand_position": brand_pos,
                "voice_branding": voice_branding,
                "brand_overlay": brand_overlay,
                "default_source": default_src,
                "research_notes": combined_research,
            })
            saved_logo_path = saved_bp.get("channel_logo_path", "")
            if logo_up is not None:
                try:
                    saved_logo_path = _save_upload(pr, logo_up, "branding", "channel_logo")
                    pr.settings["channel_logo_path"] = saved_logo_path
                    pr.save()
                except Exception as e:
                    st.warning(f"Logo upload note: {e}")
            elif saved_logo_path and Path(saved_logo_path).exists():
                pr.settings["channel_logo_path"] = saved_logo_path
                pr.save()
            config.save_brand_prefs(channel_name, brand_pos, saved_logo_path, voice_branding)
            st.session_state["tf_pid"] = pr.id
            if go_full:
                jobs.MANAGER.start_full(pr, script, extra, auto_settings=auto)
            else:
                if auto:
                    with st.spinner("Auto Cinematic Mode is choosing settings…"):
                        try:
                            jobs.apply_auto_cinematic(pr)
                        except Exception as e:  # noqa: BLE001
                            st.warning(f"Auto settings failed ({e}); using your choices.")
                jobs.MANAGER.start_plan(pr, script, extra)
            st.session_state[f"tf_was_running_{pr.id}"] = True
            st.session_state["tf_nav_next"] = "📖 Story" if go_plan else "🚀 Render & Export"
            st.rerun()
        return

    # If project already exists:
    if idea.strip() and idea.strip() != p.data["idea"] and not running:
        p.data["idea"] = idea.strip()
        p.save()
    imported_research = st.session_state.get(f"tf_imported_research_{p.id}", "")
    if research_notes != p.settings.get("research_notes", "") or (
            imported_research and imported_research not in p.settings.get("research_notes", "")):
        base_research = research_notes.strip()
        if imported_research and imported_research not in base_research:
            base_research = "\n\n".join(part for part in (base_research, imported_research.strip()) if part)
        p.settings["research_notes"] = base_research
        p.save()

    st.markdown("#### 2 · Target Duration & Timeline Pacing")
    t_col1, t_col2 = st.columns(2)
    try:
        cur_tgt = float(p.settings.get("target_duration") or 0)
    except (ValueError, TypeError):
        cur_tgt = 0.0
    if cur_tgt <= 0:
        cur_tgt = float(p.settings.get("scene_count", 8)) * float(p.settings.get("scene_duration", 6.0))
    dur_preset_names = [d[0] for d in DURATION_PRESETS]
    cur_preset_name = next((d[0] for d in DURATION_PRESETS if abs(d[1] - cur_tgt) < 1.0), "⚙️ Custom Duration")
    
    preset_sel = t_col1.selectbox("Target Video Duration Preset", dur_preset_names,
                                  index=dur_preset_names.index(cur_preset_name), key=f"tf_{p.id}_durpreset", disabled=running)
    preset_match = next((d for d in DURATION_PRESETS if d[0] == preset_sel), None)
    if preset_match and preset_match[1] > 0:
        new_tgt = preset_match[1]
    else:
        new_tgt = t_col2.number_input("Custom Target Duration (Seconds)", min_value=10.0, max_value=3600.0,
                                      value=float(cur_tgt), step=10.0, key=f"tf_{p.id}_custom_sec", disabled=running)
    if new_tgt != p.settings.get("target_duration"):
        p.settings["target_duration"] = float(new_tgt)
        p.save()

    c1, c2 = st.columns(2)
    with c1:
        setting(p, "scene_count", "slider", "Scenes (Timeline Cuts)", min_value=1, max_value=250, step=1)
    with c2:
        calc_s_dur = max(2.5, min(30.0, round(float(p.settings["target_duration"]) / max(1, p.settings["scene_count"]), 1)))
        setting(p, "scene_duration", "slider", "Seconds per scene (minimum)", min_value=2.0, max_value=30.0, step=0.5)

    target_words = int(p.settings["target_duration"] * 2.35)
    words_per_sc = max(12, int(target_words / max(1, p.settings["scene_count"])))
    st.markdown(
        f"<div class='tf-card' style='display:flex; justify-content:space-around; align-items:center; text-align:center; padding:12px; margin-bottom:12px;'>"
        f"<div><div class='tf-kpi-l'>Target Runtime</div><div class='tf-kpi' style='color:#38BDF8;'>{_fmt_time(p.settings['target_duration'])}</div></div>"
        f"<div><div class='tf-kpi-l'>Timeline Cuts</div><div class='tf-kpi'>{p.settings['scene_count']} scenes</div></div>"
        f"<div><div class='tf-kpi-l'>Pacing / Scene</div><div class='tf-kpi'>{p.settings['scene_duration']:.1f}s</div></div>"
        f"<div><div class='tf-kpi-l'>Target Spoken Words</div><div class='tf-kpi'>{target_words} words <span style='font-size:0.8rem; color:#A1A1AA;'>(~{words_per_sc}/scene)</span></div></div>"
        f"</div>",
        unsafe_allow_html=True
    )

    if p.plan and p.plan.scenes:
        cur_scenes_dur = sum(sc.duration for sc in p.plan.scenes)
        if abs(cur_scenes_dur - p.settings["target_duration"]) > 5.0:
            if st.button(f"🎯 Auto-Scale Existing {len(p.plan.scenes)} Scenes to Match Target Duration ({_fmt_time(p.settings['target_duration'])})", disabled=running):
                plan = p.plan
                jobs.auto_scale_scene_durations(plan, float(p.settings["target_duration"]))
                p.set_plan(plan)
                p.save()
                _flash(f"Rescaled {len(plan.scenes)} scenes to {_fmt_time(p.settings['target_duration'])}")
                st.rerun()

    st.markdown("#### 3 · Channel Branding & Watermark")
    b_c1, b_c2, b_c3 = st.columns([2, 1, 1])
    with b_c1:
        setting(p, "channel_name", "text", "Channel Name", placeholder="e.g. theMedNurses")
    with b_c2:
        setting(p, "brand_position", "select", "Watermark Position", options=BRAND_POSITIONS)
    with b_c3:
        logo_up = st.file_uploader("Upload / Replace Logo", type=["png", "jpg", "jpeg", "webp"], key=f"tf_{p.id}_logoup")
        if logo_up is not None and st.button("Use Logo Upload", key=f"tf_{p.id}_applylogo"):
            try:
                saved_logo = _save_upload(p, logo_up, "branding", "channel_logo")
                p.settings["channel_logo_path"] = saved_logo
                config.save_brand_prefs(p.settings["channel_name"], p.settings["brand_position"], saved_logo, p.settings["voice_branding"])
                p.save()
                _flash("Channel logo updated")
                st.rerun()
            except Exception as e:
                st.error(f"Logo upload failed: {e}")

    b_c4, b_c5 = st.columns(2)
    with b_c4:
        setting(p, "voice_branding", "toggle", "🎙️ AI Mentions Channel Name in Voice (Intro Hook & Outro CTA)")
    with b_c5:
        setting(p, "brand_overlay", "toggle", "🏷️ Burn Glassmorphic Channel Watermark on Video")

    if p.settings.get("channel_name") or p.settings.get("channel_logo_path"):
        _display_brand_badge(p.settings.get("channel_name", ""), p.settings.get("channel_logo_path"))

    st.markdown("#### 4 · Direction & Cinematic Look")
    if p.data.get("auto_reason"):
        st.caption(f"🪄 Auto Cinematic: {p.data['auto_reason']}")
    c1, c2, c3 = st.columns(3)
    with c1:
        setting(p, "style", "select", "Visual style", options=list(cinema.STYLES))
        setting(p, "aspect", "select", "Format", options=list(cinema.ASPECTS))
    with c2:
        setting(p, "language", "select", "Narration language", options=list(tts.EDGE_VOICES))
        setting(p, "default_source", "select", "Default visual source", options=FREE_SOURCES,
                format_func=lambda k: SOURCES[k])
    with c3:
        setting(p, "tone", "text", "Tone", placeholder="awe-inspiring, hopeful, tense…")
        setting(p, "audience", "text", "Audience", placeholder="general YouTube audience, sci-fi fans…")

    b0, b1, b2 = st.columns(3)
    if b0.button("🪄 AI: choose optimal settings", width="stretch", disabled=running):
        with st.spinner("Analysing your idea…"):
            try:
                jobs.apply_auto_cinematic(p)
                _reset_widgets(p.id)
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"Auto Cinematic failed: {e}")
    has_plan = bool(p.plan and p.plan.scenes)
    if b1.button("📝 " + ("Re-generate story & plan" if has_plan else "Generate story & plan"), width="stretch",
                 disabled=running or not p.data["idea"]):
        jobs.MANAGER.start_plan(p, script, extra)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    if b2.button("🎬 Generate full film (plan → render)", type="primary", width="stretch",
                 disabled=running or not p.data["idea"]):
        jobs.MANAGER.start_full(p, script, extra)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    if has_plan:
        st.info("A plan already exists: re-generating replaces the story and scenes (rendered files stay in the "
                "project folder until overwritten).")


def page_story() -> None:
    p = _project()
    plan = p.plan if p else None
    if not plan:
        st.info("Generate a plan in **✨ Create** first.")
        return
    running = _running(p)
    rev = p.data.get("rev", 0)
    modes = ["youtube_narrated", "cinema_screenplay"]
    mode = st.selectbox(
        "Production mode", modes,
        index=modes.index(p.settings.get("production_mode", "youtube_narrated"))
        if p.settings.get("production_mode", "youtube_narrated") in modes else 0,
        format_func=lambda value: {
            "youtube_narrated": "YouTube narrated (existing workflow)",
            "cinema_screenplay": "Cinema screenplay",
        }[value],
        key=f"tf_{p.id}_story_production_mode", disabled=running,
    )
    if mode != p.settings.get("production_mode", "youtube_narrated"):
        p.settings["production_mode"] = mode
        p.save()
    if mode == "cinema_screenplay":
        with st.expander("🎭 Fountain screenplay → cinematic coverage", expanded=True):
            screenplay = st.text_area(
                "Screenplay draft",
                value=str(p.data.get("screenplay_draft", "")),
                height=220,
                key=f"tf_{p.id}_screenplay_draft",
                disabled=running,
                help="Use INT./EXT. headings, action, CHARACTER cues and dialogue. Optional annotations: SUBTEXT:, "
                     "PAUSE 2s, STATE: and CLEAR:.",
            )
            if st.button(
                "Split screenplay into coverage shots",
                key=f"tf_{p.id}_screenplay_split",
                type="primary", disabled=running or not screenplay.strip(),
            ):
                try:
                    new_plan = planner.plan_from_fountain(
                        screenplay, p.data.get("idea", ""), p.settings.get("style", "Hollywood Blockbuster"),
                        float(p.settings.get("scene_duration", 6.0)),
                    )
                    jobs.flag_hero_scenes(new_plan)
                    filmmaking.assign_shot_tiers(new_plan, p.settings)
                    p.data["screenplay_draft"] = screenplay
                    p.settings["scene_count"] = len(new_plan.scenes)
                    p.set_plan(new_plan)
                    p.save()
                    _flash(f"Created {len(new_plan.scenes)} screenplay coverage shots")
                    st.rerun()
                except (TypeError, ValueError) as exc:
                    st.error(f"Could not split screenplay: {exc}")
    with st.form(f"tf_{p.id}_story_{rev}"):
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Film title", plan.title)
        genre = c2.text_input("Genre", plan.genre)
        logline = st.text_input("Logline", plan.logline)
        hook = st.text_input("Opening hook (first 5 seconds)", plan.hook)
        storyline = st.text_area("Storyline", plan.storyline, height=140)
        c3, c4 = st.columns(2)
        visual = c3.text_area("Visual identity", plan.visual_identity, height=90)
        ending = c4.text_area("Ending", plan.ending, height=90)
        mood = st.selectbox("Soundtrack mood", cinema.MUSIC_MOODS[:-1],
                            index=cinema.MUSIC_MOODS.index(plan.music_mood) if plan.music_mood in cinema.MUSIC_MOODS else 0)
        st.markdown("**YouTube metadata**")
        yt_title = st.text_input("YouTube title", plan.youtube_title)
        yt_desc = st.text_area("YouTube description", plan.youtube_description, height=80)
        tags = st.text_input("Tags (comma separated)", ", ".join(plan.tags))
        if st.form_submit_button("💾 Save story", type="primary", disabled=running):
            plan.title, plan.genre, plan.logline, plan.hook, plan.storyline = title, genre, logline, hook, storyline
            plan.visual_identity, plan.ending, plan.music_mood = visual, ending, mood
            plan.youtube_title, plan.youtube_description = yt_title, yt_desc
            plan.tags = [t.strip() for t in tags.split(",") if t.strip()]
            p.set_plan(plan)
            p.save()
            _flash("Story saved")
            st.rerun()
    st.markdown("#### 📊 Story motion-graphic treatment")
    st.caption("Planner-suggested factual beats are retained automatically. You can also apply a template to selected scenes.")
    with st.container(border=True):
        story_scenes = st.multiselect(
            "Story scenes",
            options=[scene.id for scene in plan.scenes],
            default=[scene.id for scene in plan.scenes if scene.video_source == "procedural_3d_2d"],
            format_func=lambda scene_id: next(
                (f"{index + 1}. {scene.title}" for index, scene in enumerate(plan.scenes) if scene.id == scene_id),
                scene_id,
            ),
            key=f"tf_{p.id}_story_procedural_scenes",
        )
        template = st.selectbox("Procedural template", procedural.TEMPLATES,
                                key=f"tf_{p.id}_story_procedural_template")
        if st.button("Apply template to selected story scenes", disabled=running or not story_scenes):
            for scene in plan.scenes:
                if scene.id in story_scenes:
                    scene.video_source = "procedural_3d_2d"
                    if scene.procedural_template != template:
                        scene.procedural_props = {}
                    scene.procedural_template = template
            p.set_plan(plan)
            p.save()
            _flash(f"Applied {template} to {len(story_scenes)} scene(s)")
            st.rerun()
    st.markdown("#### 🎭 Characters: consistent looks and reference images")
    st.caption("Each scene prompt repeats the character's look text. A reference image is also sent to engines that "
               "support references (Cloudflare FLUX.2, OpenRouter, Gemini) for stronger consistency.")
    refs = p.settings.get("char_refs") or {}
    voices = tts.voice_options(p.settings["language"], p.settings.get("voice_engine", "edge"))
    vlabels = {v: lab for v, lab in voices}
    for ci, ch in enumerate(plan.characters):
        with st.container(border=True):
            a, b = st.columns([1, 3])
            with a:
                ref = refs.get(ch.name)
                if ref and Path(ref).exists():
                    st.image(ref, width="stretch")
                else:
                    st.caption("No reference image")
                up = st.file_uploader("Upload reference", type=["png", "jpg", "jpeg", "webp"],
                                      key=f"tf_{p.id}_chup_{ci}_{rev}", label_visibility="collapsed")
                if up is not None and st.button("Use upload", key=f"tf_{p.id}_chuse_{ci}"):
                    path = _save_upload(p, up, "characters", f"{ci}_{int(time.time())}")
                    p.settings.setdefault("char_refs", {})[ch.name] = path
                    p.save()
                    st.rerun()
                if st.button("🎨 Generate reference", key=f"tf_{p.id}_chgen_{ci}", disabled=running,
                             width="stretch"):
                    jobs.MANAGER.start_task(p, "character",
                                            lambda pr, ev, nm=ch.name: jobs.generate_character_ref(pr, nm, pr.log))
                    st.session_state[f"tf_was_running_{p.id}"] = True
                    st.rerun()
                turnaround = (p.data.get("character_turnarounds") or {}).get(ch.name, "")
                can_turnaround = bool(
                    ref and Path(ref).is_file()
                    and p.settings.get("comfyui_image_workflow_json")
                    and (p.settings.get("comfyui_url") or config.comfyui_url())
                )
                if st.button(
                    "🧍 Generate 3-angle character turnaround sheet",
                    key=f"tf_{p.id}_turnaround_{ci}",
                    disabled=running or not can_turnaround,
                    width="stretch",
                    help="Requires a character reference and an exported identity workflow configured in Providers.",
                ):
                    if jobs.MANAGER.start_task(
                        p, "character_turnaround",
                        lambda pr, _event, nm=ch.name: jobs.generate_character_turnaround(pr, nm, pr.log),
                    ):
                        st.session_state[f"tf_was_running_{p.id}"] = True
                        st.rerun()
                    st.warning("Another background job is already running.")
                if turnaround and Path(turnaround).is_file():
                    st.image(turnaround, caption=f"{ch.name} · generated 3-angle turnaround", width="stretch")
                    if st.button(
                        "Use turnaround as master character reference",
                        key=f"tf_{p.id}_approve_turnaround_{ci}",
                        disabled=running,
                    ):
                        p.settings.setdefault("char_refs", {})[ch.name] = turnaround
                        bible = jobs.ensure_visual_bible(p)
                        entry = next((item for item in bible.get("characters", [])
                                      if str(item.get("name", "")).casefold() == ch.name.casefold()), None)
                        if entry is not None:
                            entry["referenceImagePath"] = turnaround
                            bible["approved"] = False
                            p.data["visualBible"] = bible
                        p.save()
                        st.success("Turnaround approved as the character's master reference.")
                        st.rerun()
                if ref and st.button("Remove", key=f"tf_{p.id}_chrm_{ci}"):
                    p.settings["char_refs"].pop(ch.name, None)
                    p.save()
                    st.rerun()
            with b:
                with st.form(f"tf_{p.id}_char_{ci}_{rev}"):
                    n1, n2 = st.columns(2)
                    name = n1.text_input("Name", ch.name)
                    role = n2.text_input("Role", ch.role)
                    look = st.text_area("Visual look (reused in every prompt)", ch.look, height=80)
                    physical = st.columns(2)
                    age_range = physical[0].text_input("Age range", ch.age_range)
                    face = physical[1].text_input("Face description", ch.face)
                    physical = st.columns(2)
                    hair = physical[0].text_input("Hair style and colour", ch.hair)
                    eye_colour = physical[1].text_input("Eye colour", ch.eye_colour)
                    physical = st.columns(2)
                    body_proportions = physical[0].text_input("Body proportions", ch.body_proportions)
                    distinctive_features = physical[1].text_input(
                        "Distinctive features", ch.distinctive_features
                    )
                    clothing = st.text_input("Wardrobe / clothing continuity", ch.clothing)
                    accessories = st.text_input("Accessories", ch.accessories)
                    pers = st.text_input("Personality", ch.personality)
                    cv = p.settings.get("character_voices", {}).get(ch.name, "")
                    opts = [""] + [v for v, _ in voices]
                    voice = st.selectbox("Dialogue voice", opts, index=opts.index(cv) if cv in opts else 0,
                                         format_func=lambda v: "Auto (by gender)" if not v else vlabels.get(v, v))
                    if st.form_submit_button("💾 Save character", disabled=running):
                        old = ch.name
                        ch.name, ch.role, ch.look, ch.personality = name, role, look, pers
                        ch.age_range, ch.face, ch.hair, ch.eye_colour = age_range, face, hair, eye_colour
                        ch.body_proportions, ch.clothing = body_proportions, clothing
                        ch.accessories, ch.distinctive_features = accessories, distinctive_features
                        if old != name:
                            for sc in plan.scenes:
                                sc.characters = [name if x == old else x for x in sc.characters]
                                for d in sc.dialogue:
                                    if d.speaker == old:
                                        d.speaker = name
                            if old in refs:
                                p.settings["char_refs"][name] = p.settings["char_refs"].pop(old)
                        p.settings.setdefault("character_voices", {})[name] = voice
                        p.set_plan(plan)
                        p.save()
                        _flash(f"Character {name} saved")
                        st.rerun()
    with st.expander("🎭 Performance animation & lip-sync", expanded=False):
        selected_character = st.selectbox(
            "Character", [ch.name for ch in plan.characters] if plan.characters else [],
            key=f"tf_{p.id}_performance_character",
        )
        performance_upload = st.file_uploader(
            "Authorized performance reference",
            type=["mp4", "mov", "mkv", "wav", "mp3", "png", "jpg", "jpeg"],
            key=f"tf_{p.id}_performance_upload",
        )
        consent = st.toggle(
            "I have consent to use this real-person performance",
            value=bool(p.settings.get("advanced_performance_consent", False)),
            key=f"tf_{p.id}_performance_consent",
        )
        if st.button("Create performance plan", key=f"tf_{p.id}_performance_plan"):
            if not performance_upload:
                st.warning("Upload an authorized performance reference first.")
            else:
                try:
                    performance_path = _save_upload(
                        p, performance_upload, "performance",
                        f"{int(time.time())}_{performance_upload.name}",
                    )
                    character = next(
                        (ch.model_dump() for ch in plan.characters if ch.name == selected_character),
                        {"name": selected_character},
                    )
                    plan_result = advanced_features.performance_animation_plan(
                        character,
                        {"path": performance_path, "real_person": consent},
                        consent_acknowledged=consent,
                    )
                    p.data.setdefault("performance_plans", []).append(plan_result)
                    p.save()
                    st.success("Performance plan created. Actual transfer depends on the installed workflow.")
                    st.json(plan_result)
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
    if st.button("➕ Add character", disabled=running):
        plan.characters.append(planner.Character(name=f"Character {len(plan.characters) + 1}"))
        p.set_plan(plan)
        p.save()
        st.rerun()
    st.markdown("#### 🏙️ Environment Bible")
    if st.button("➕ Add location", key=f"tf_{p.id}_add_environment", disabled=running):
        plan.environments.append(planner.Environment(name=f"Location {len(plan.environments) + 1}"))
        p.set_plan(plan)
        p.save()
        st.rerun()
    with st.form(f"tf_{p.id}_envs_{rev}"):
        environment_edits = []
        for ei, environment in enumerate(plan.environments):
            st.markdown(f"**{environment.name or f'Location {ei + 1}'}**")
            fields = st.columns(2)
            name = fields[0].text_input("Location name", environment.name, key=f"tf_{p.id}_env_name_{environment.id}_{rev}")
            architecture = fields[1].text_input(
                "Architecture", environment.architecture, key=f"tf_{p.id}_env_arch_{environment.id}_{rev}"
            )
            layout = st.text_input("Layout / geography", environment.layout,
                                   key=f"tf_{p.id}_env_layout_{environment.id}_{rev}")
            look = st.text_area("Location visual description", environment.look, height=60,
                                key=f"tf_{p.id}_env_look_{environment.id}_{rev}")
            fields = st.columns(3)
            palette = fields[0].text_input("Palette", environment.palette, key=f"tf_{p.id}_env_palette_{environment.id}_{rev}")
            weather = fields[1].text_input("Typical weather", environment.weather, key=f"tf_{p.id}_env_weather_{environment.id}_{rev}")
            time_of_day = fields[2].text_input("Typical time of day", environment.time_of_day,
                                               key=f"tf_{p.id}_env_time_{environment.id}_{rev}")
            lighting = st.text_input("Lighting direction / signature", environment.lighting,
                                     key=f"tf_{p.id}_env_light_{environment.id}_{rev}")
            background = st.text_input(
                "Fixed background landmarks (comma-separated)",
                ", ".join(environment.background_elements),
                key=f"tf_{p.id}_env_background_{environment.id}_{rev}",
            )
            props = st.text_input(
                "Regular location props (comma-separated)", ", ".join(environment.props),
                key=f"tf_{p.id}_env_props_{environment.id}_{rev}",
            )
            uploads = st.file_uploader(
                "Location reference images", type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True, key=f"tf_{p.id}_env_refs_{environment.id}_{rev}",
            )
            environment_edits.append({
                "item": environment, "name": name, "architecture": architecture, "layout": layout,
                "look": look, "palette": palette, "weather": weather, "time_of_day": time_of_day,
                "lighting": lighting, "background": background, "props": props, "uploads": uploads,
            })
        if st.form_submit_button("💾 Save Environment Bible", disabled=running):
            for edit in environment_edits:
                environment = edit["item"]
                old_name = environment.name
                environment.name = edit["name"].strip()
                if old_name and old_name != environment.name:
                    for scene in plan.scenes:
                        if scene.environment.casefold() == old_name.casefold():
                            scene.environment = environment.name
                environment.architecture = edit["architecture"]
                environment.layout = edit["layout"]
                environment.look = edit["look"]
                environment.palette = edit["palette"]
                environment.weather = edit["weather"]
                environment.time_of_day = edit["time_of_day"]
                environment.lighting = edit["lighting"]
                environment.background_elements = [x.strip() for x in edit["background"].split(",") if x.strip()]
                environment.props = [x.strip() for x in edit["props"].split(",") if x.strip()]
                saved_refs = [
                    _save_upload(p, upload, "environments", f"{environment.id}_{int(time.time() * 1000)}_{index}")
                    for index, upload in enumerate(edit["uploads"] or [])
                ]
                environment.reference_images = list(dict.fromkeys(
                    [*environment.reference_images, *saved_refs]
                ))
            p.set_plan(plan)
            p.save()
            _flash("Environment Bible saved")
            st.rerun()
    for environment in plan.environments:
        with st.container(border=True):
            st.caption(
                f"{environment.name or 'Location'} · "
                f"{len([path for path in environment.reference_images if path and Path(path).is_file()])} reference(s)"
            )
            approve_image = st.checkbox(
                "I approve one reference-image generation request",
                key=f"tf_{p.id}_env_ref_approve_{environment.id}",
                disabled=running or not environment.visual_description().strip(),
            )
            if st.button(
                f"Generate reference for {environment.name or 'location'}",
                key=f"tf_{p.id}_env_ref_generate_{environment.id}",
                disabled=running or not approve_image or not environment.visual_description().strip(),
            ):
                if jobs.MANAGER.start_task(
                    p, "environment_reference",
                    lambda project, _event, entity_id=environment.id:
                    jobs.generate_bible_reference(project, "environment", entity_id, project.log),
                ):
                    st.session_state[f"tf_was_running_{p.id}"] = True
                    st.rerun()
                st.warning("Another job is already running for this project.")

    st.markdown("#### 🧳 Object Bible")
    if st.button("➕ Add recurring object", key=f"tf_{p.id}_add_object", disabled=running):
        plan.objects.append(planner.StoryObject(name=f"Object {len(plan.objects) + 1}"))
        p.set_plan(plan)
        p.save()
        st.rerun()
    with st.form(f"tf_{p.id}_objects_{rev}"):
        object_edits = []
        for oi, item in enumerate(plan.objects):
            fields = st.columns([1, 2])
            name = fields[0].text_input("Prop / object name", item.name, key=f"tf_{p.id}_obj_name_{item.id}_{rev}")
            description = fields[1].text_input(
                "Stable appearance and story significance", item.description,
                key=f"tf_{p.id}_obj_description_{item.id}_{rev}",
            )
            uploads = st.file_uploader(
                "Prop reference images", type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True, key=f"tf_{p.id}_obj_refs_{item.id}_{rev}",
            )
            object_edits.append({"item": item, "name": name, "description": description, "uploads": uploads})
        if st.form_submit_button("💾 Save Object Bible", disabled=running):
            for edit in object_edits:
                item = edit["item"]
                old_name = item.name
                item.name = edit["name"].strip()
                if old_name and old_name != item.name:
                    for scene in plan.scenes:
                        scene.objects = [
                            item.name if name.casefold() == old_name.casefold() else name
                            for name in scene.objects
                        ]
                item.description = edit["description"]
                saved_refs = [
                    _save_upload(p, upload, "objects", f"{item.id}_{int(time.time() * 1000)}_{index}")
                    for index, upload in enumerate(edit["uploads"] or [])
                ]
                item.reference_images = list(dict.fromkeys([*item.reference_images, *saved_refs]))
                item.scenes = [scene.id for scene in plan.scenes
                               if any(name.casefold() == item.name.casefold() for name in scene.objects)]
            p.set_plan(plan)
            p.save()
            _flash("Object Bible saved")
            st.rerun()
    for item in plan.objects:
        with st.container(border=True):
            st.caption(
                f"{item.name or 'Object'} · "
                f"{len([path for path in item.reference_images if path and Path(path).is_file()])} reference(s)"
            )
            approve_image = st.checkbox(
                "I approve one reference-image generation request",
                key=f"tf_{p.id}_obj_ref_approve_{item.id}",
                disabled=running or not item.description.strip(),
            )
            if st.button(
                f"Generate reference for {item.name or 'object'}",
                key=f"tf_{p.id}_obj_ref_generate_{item.id}",
                disabled=running or not approve_image or not item.description.strip(),
            ):
                if jobs.MANAGER.start_task(
                    p, "object_reference",
                    lambda project, _event, entity_id=item.id:
                    jobs.generate_bible_reference(project, "object", entity_id, project.log),
                ):
                    st.session_state[f"tf_was_running_{p.id}"] = True
                    st.rerun()
                st.warning("Another job is already running for this project.")


def _scene_editor(p: jobs.Project, plan: planner.CinematicPlan, i: int, running: bool) -> None:
    sc = plan.scenes[i]
    st_ = p.state(sc.id)
    rev = p.data.get("rev", 0)
    bible = jobs.ensure_visual_bible(p)
    visual_locked = not bible.get("required") or bible.get("approved")
    status = st_.get("status", "pending")
    head = f"{STATUS_ICON.get(status, '•')} Scene {i + 1} · {sc.title or 'Untitled'} · {sc.duration:.0f}s · {SOURCES.get(sc.source, sc.source)}"
    with st.expander(head, expanded=st.session_state.get("tf_open_scene") == sc.id):
        left, right = st.columns([2, 3])
        with left:
            img = st_.get("locked_image") or st_.get("image")
            vid = st_.get("ai_video") if sc.source == "ai_video" else st_.get("stock") if sc.source == "stock_video" else None
            if sc.source == "upload" and st_.get("upload"):
                up = st_["upload"]
                (st.video if Path(up).suffix.lower() in (".mp4", ".mov", ".webm", ".m4v", ".mkv") else st.image)(up)
            elif vid and Path(vid).exists():
                st.video(vid)
            elif img and Path(img).exists():
                st.image(img, width="stretch")
            else:
                st.markdown("<div class='tf-card' style='text-align:center;color:#71717A;padding:48px 0'>No visual yet</div>",
                            unsafe_allow_html=True)
            meta = []
            if st_.get("image_engine"):
                meta.append(f"image: {images.ENGINES[st_['image_engine']].label if st_['image_engine'] in images.ENGINES else st_['image_engine']}")
            if st_.get("image_credit"):
                meta.append(st_["image_credit"])
            if st_.get("locked_image"):
                meta.append("🔒 locked image")
            if st_.get("stock_credit"):
                meta.append(st_["stock_credit"])
            if st_.get("image_engine") == "pollinations_free":
                meta.append("Pollinations free tier may add a small logo")
            if st_.get("ai_video_error"):
                meta.append(f"AI video fallback: {st_['ai_video_error'][:90]}")
            if st_.get("error"):
                st.error(st_["error"][:300])
            if meta:
                st.caption(" · ".join(meta))
            if st_.get("clip") and Path(st_["clip"]).exists() and status == "done":
                with st.popover("▶ Rendered clip", width="stretch"):
                    st.video(st_["clip"])
            vars_ = [v for v in st_.get("variations", []) if Path(v["path"]).exists()]
            if vars_:
                st.caption("Variations: pick one to lock it for this scene")
                vc = st.columns(min(3, len(vars_)))
                for vi, v in enumerate(vars_[-3:]):
                    with vc[vi % len(vc)]:
                        st.image(v["path"], width="stretch")
                        if st.button("Use", key=f"tf_{p.id}_usevar_{sc.id}_{vi}", disabled=running):
                            with p.lock:
                                st_["locked_image"] = v["path"]
                                st_["seed"] = v["seed"]
                            p.save()
                            st.rerun()
            r1, r2 = st.columns(2)
            if st_.get("locked_image") and r1.button("🔓 Unlock image", key=f"tf_{p.id}_unlock_{sc.id}", disabled=running):
                st_.pop("locked_image", None)
                p.save()
                st.rerun()
            if sc.source == "stock_video" and r2.button("🔁 Other clip", key=f"tf_{p.id}_stockvar_{sc.id}",
                                                         disabled=running):
                st_["stock_variant"] = int(st_.get("stock_variant", 0)) + 1
                p.save()
                jobs.MANAGER.start_render(p, [sc.id], assemble=False, assets_only=True)
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
        with right:
            with st.form(f"tf_{p.id}_scene_{sc.id}_{rev}"):
                c1, c2, c3 = st.columns([3, 2, 1])
                title = c1.text_input("Title", sc.title)
                source_options = FREE_SOURCES
                source_value = sc.source if sc.source in source_options else "original_motion"
                source = c2.selectbox("Visual source", source_options, index=source_options.index(source_value),
                                      format_func=lambda k: SOURCES[k])
                duration = c3.number_input("Min sec", 2.0, 30.0, float(sc.duration), 0.5)
                chapter = st.text_input("Chapter", sc.chapter or "Chapter 1", max_chars=80)
                purpose = st.text_input("Story purpose of this shot", sc.purpose, max_chars=240)
                character_names = [item.name for item in plan.characters if item.name]
                selected_characters = st.multiselect(
                    "Characters in shot", character_names,
                    default=[name for name in sc.characters if name in character_names],
                    key=f"tf_{p.id}_scene_characters_{sc.id}_{rev}",
                )
                environment_names = [item.name for item in plan.environments if item.name]
                environment_options = [""] + environment_names
                environment_index = environment_options.index(
                    next((name for name in environment_names if name.casefold() == sc.environment.casefold()), "")
                )
                environment = st.selectbox(
                    "Environment Bible location", environment_options, index=environment_index,
                    key=f"tf_{p.id}_scene_environment_{sc.id}_{rev}",
                )
                object_names = [item.name for item in plan.objects if item.name]
                selected_objects = st.multiselect(
                    "Important recurring props", object_names,
                    default=[name for name in sc.objects if name in object_names],
                    key=f"tf_{p.id}_scene_objects_{sc.id}_{rev}",
                )
                narration = st.text_area("Narration (voice-over)", sc.narration, height=90)
                dialogue = st.text_area("Dialogue (one line per speaker: `Name: line`)",
                                        "\n".join(f"{d.speaker}: {d.line}" for d in sc.dialogue), height=60)
                image_prompt = st.text_area("Image prompt", sc.image_prompt, height=110)
                n1, n2 = st.columns(2)
                negative = n1.text_input("Negative prompt", sc.negative_prompt)
                stock_q = n2.text_input("Stock footage keywords", sc.stock_query)
                video_prompt = st.text_input("Motion direction (local free motion)", sc.video_prompt)
                mv1, mv2, mv3, mv4 = st.columns(4)
                video_source_value = sc.video_source if sc.video_source in VIDEO_SOURCES else "original_motion"
                video_source = mv1.selectbox(
                    "Scene motion engine", list(VIDEO_SOURCES),
                    index=list(VIDEO_SOURCES).index(video_source_value),
                    format_func=lambda key: VIDEO_SOURCES[key],
                )
                preset_value = sc.motion_preset if sc.motion_preset in jobs.MOTION_PRESETS else "dolly_in"
                motion_preset = mv2.selectbox("Motion preset", list(jobs.MOTION_PRESETS),
                                              index=list(jobs.MOTION_PRESETS).index(preset_value))
                intensity_value = sc.depth_intensity if sc.depth_intensity in ("subtle", "medium", "cinematic") else "medium"
                depth_intensity = mv3.selectbox("Depth intensity", ["subtle", "medium", "cinematic"],
                                                index=["subtle", "medium", "cinematic"].index(intensity_value))
                depth_dof = mv4.slider("DepthFlow DOF", 0.0, 1.0, max(0.0, min(1.0, float(sc.depth_dof))), 0.05,
                                       help="Subtle lens blur for the DepthFlow 3D engine.")
                procedural_template = st.selectbox(
                    "Motion-graphic template", procedural.TEMPLATES,
                    index=procedural.TEMPLATES.index(sc.procedural_template)
                    if sc.procedural_template in procedural.TEMPLATES else 0,
                    disabled=video_source != "procedural_3d_2d",
                )
                procedural_props_text = ""
                worker_props = {}
                model_uploads = None
                if video_source == "procedural_3d_2d":
                    procedural_props_text = st.text_area(
                        "Template props (strict JSON)",
                        json.dumps(sc.procedural_props, ensure_ascii=False, indent=2),
                        height=150,
                        help="Edit template-specific fields as JSON. Brand colors, channel name, title, aspect and duration "
                             "are inherited from the project and scene.",
                    )
                    if procedural_template == "3d_model_showcase":
                        model_uploads = st.file_uploader(
                            "Upload a .glb model or a .gltf plus its buffer/texture files",
                            type=["glb", "gltf", "bin", "png", "jpg", "jpeg", "webp"],
                            accept_multiple_files=True,
                            key=f"tf_{p.id}_model_{sc.id}_{rev}",
                        )
                    st.caption("Supported: 3d_bar_chart, 3d_stat_callout, comparison_split, timeline_journey, "
                               "process_flow, quote_evidence_card, map_route_animator, 3d_model_showcase. "
                               "Evidence citations must match Story research sources.")
                elif video_source == "manim_math":
                    math_templates = ["compounding_curve", "equation_transform", "balance_sheet_flow"]
                    worker_props["worker_template"] = st.selectbox(
                        "Safe Manim template", math_templates,
                        index=math_templates.index(sc.procedural_props.get("worker_template", math_templates[0]))
                        if sc.procedural_props.get("worker_template") in math_templates else 0,
                    )
                    if worker_props["worker_template"] == "compounding_curve":
                        worker_props["principal"] = st.number_input(
                            "Starting value", min_value=0.1, max_value=100000.0,
                            value=float(sc.procedural_props.get("principal", 100.0)),
                        )
                        worker_props["annual_rate"] = st.slider(
                            "Annual growth rate", 0.0, 1.0,
                            max(0.0, min(1.0, float(sc.procedural_props.get("annual_rate", 0.08)))), 0.01,
                        )
                        worker_props["y_max"] = st.number_input(
                            "Chart maximum", min_value=10.0, max_value=1000000.0,
                            value=float(sc.procedural_props.get("y_max", 250.0)),
                        )
                    elif worker_props["worker_template"] == "equation_transform":
                        worker_props["equation"] = st.text_input(
                            "Starting equation", str(sc.procedural_props.get("equation", "A = B + C")),
                            max_chars=100,
                        )
                        worker_props["result"] = st.text_input(
                            "Transformed equation", str(sc.procedural_props.get("result", "A - C = B")),
                            max_chars=100,
                        )
                    st.caption("Only the three built-in, parameter-validated math animations run; model-provided code is never executed.")
                elif video_source == "blender_3d":
                    worker_props["modelScale"] = st.number_input(
                        "GLB/GLTF model scale", min_value=0.01, max_value=100.0,
                        value=float(sc.procedural_props.get("modelScale", 1.0)),
                    )
                    model_uploads = st.file_uploader(
                        "Upload a .glb model or a .gltf plus its buffer/texture files",
                        type=["glb", "gltf", "bin", "png", "jpg", "jpeg", "webp"],
                        accept_multiple_files=True,
                        key=f"tf_{p.id}_blender_model_{sc.id}_{rev}",
                    )
                    st.caption("Blender renders an animated camera flythrough of a local model. No LLM-generated Blender scripts run.")
                g1, g2, g3, g4 = st.columns(4)
                cam = g1.selectbox("Camera move", list(cinema.CAMERA_MOVES), index=list(cinema.CAMERA_MOVES).index(sc.camera_move))
                shot = g2.selectbox("Shot", cinema.SHOT_TYPES, index=cinema.SHOT_TYPES.index(sc.shot_type))
                angle = g3.selectbox("Angle", cinema.CAMERA_ANGLES, index=cinema.CAMERA_ANGLES.index(sc.camera_angle))
                light = g4.selectbox("Lighting", cinema.LIGHTING, index=cinema.LIGHTING.index(sc.lighting))
                shot_row1 = st.columns(3)
                camera_position = shot_row1[0].text_input(
                    "Camera position", sc.camera_position, placeholder="e.g. behind subject, screen left"
                )
                depth_of_field = shot_row1[1].text_input(
                    "Depth of field", sc.depth_of_field, placeholder="e.g. shallow focus on eyes"
                )
                generation_method = shot_row1[2].text_input(
                    "Generation method", sc.generation_method, placeholder="e.g. local Wan image-to-video"
                )
                shot_row2 = st.columns(2)
                background_activity = shot_row2[0].text_input(
                    "Background activity", sc.background_activity
                )
                movement_direction = shot_row2[1].text_input(
                    "Movement / screen direction", sc.movement_direction
                )
                shot_row3 = st.columns(2)
                opening_frame = shot_row3[0].text_area(
                    "Opening-frame description", sc.opening_frame, height=58
                )
                ending_frame = shot_row3[1].text_area(
                    "Ending-frame description", sc.ending_frame, height=58
                )
                screen_row = st.columns(2)
                screenplay_heading = screen_row[0].text_input("Screenplay scene heading", sc.screenplay_heading)
                subtext = screen_row[1].text_input("Playable subtext", sc.subtext)
                pause_row = st.columns(3)
                dramatic_pause = pause_row[0].number_input(
                    "Dramatic pause (s)", 0.0, 30.0, float(sc.dramatic_pause_sec), 0.25,
                )
                continuity_mode = pause_row[1].selectbox(
                    "Continuity mode", ["jump_to", "extend"],
                    index=["jump_to", "extend"].index(sc.continuity_mode),
                    format_func=lambda value: {
                        "extend": "Extend prior motion",
                        "jump_to": "Jump to angle, same moment",
                    }[value],
                    help="Extend continues prior motion; Jump to angle preserves the moment, people, lighting and geography.",
                )
                eyeline_directions = ["left", "right", "center", "camera"]
                eyeline = pause_row[2].selectbox(
                    "Eyeline direction", eyeline_directions,
                    index=eyeline_directions.index(sc.eyeline_direction),
                )
                state_row = st.columns(2)
                world_state_tags = state_row[0].text_input(
                    "Persistent world state (comma separated)", ", ".join(sc.world_state_tags),
                    help="Physical details carry into downstream prompts until cleared.",
                )
                world_state_clears = state_row[1].text_input(
                    "Clear prior state (comma separated)", ", ".join(sc.world_state_clears),
                )
                if sc.shot_tier:
                    st.caption(f"Automatic $0 shot tier: Tier {sc.shot_tier}")
                reference_options = [
                    *[f"character:{name}" for name in character_names],
                    *[f"environment:{name}" for name in environment_names],
                    *[f"object:{name}" for name in object_names],
                    "style", "composition", "previous_scene_final_frame",
                ]
                required_references = st.multiselect(
                    "Required continuity references",
                    reference_options,
                    default=[item for item in sc.required_references if item in reference_options],
                    key=f"tf_{p.id}_scene_refs_{sc.id}_{rev}",
                )
                h1, h2, h3, h4 = st.columns(4)
                atmo = h1.selectbox("Atmosphere", list(cinema.ATMOSPHERES), index=list(cinema.ATMOSPHERES).index(sc.atmosphere),
                                    format_func=lambda k: cinema.ATMOSPHERES[k])
                grades = [""] + list(cinema.GRADES)
                grade = h2.selectbox("Colour grade", grades, index=grades.index(sc.color_grade) if sc.color_grade in grades else 0,
                                     format_func=lambda g: g or "Project default")
                anim = h3.selectbox("Animation effect", cinema.ANIMATION_EFFECTS,
                                    index=cinema.ANIMATION_EFFECTS.index(sc.animation))
                trans = h4.selectbox("Transition out", list(cinema.TRANSITIONS), index=list(cinema.TRANSITIONS).index(sc.transition))
                k1, k2, k3, k4 = st.columns(4)
                cues = ["", "calm", "build", "tension", "climax", "resolve", "silence"]
                cue = k1.selectbox("Music cue", cues, index=cues.index(sc.music_cue) if sc.music_cue in cues else 0,
                                   format_func=lambda c: c or "Auto (story arc)")
                sfx = k2.selectbox("Sound effect", cinema.SFX, index=cinema.SFX.index(sc.sfx))
                amb = k3.selectbox("Ambience", cinema.AMBIENCES, index=cinema.AMBIENCES.index(sc.ambience))
                ok = ["Title", "Subtitle", "Lower third", "Chapter"]
                okind = k4.selectbox("Overlay type", ok, index=ok.index(sc.overlay_kind) if sc.overlay_kind in ok else 0)
                acoustic_description = next(
                    (f"{item.name} {item.description}" for item in plan.environments
                     if item.name.casefold() == environment.casefold()),
                    environment,
                )
                acoustic_description = f"{acoustic_description} {atmo} {sc.ambience}"
                acoustic_options = ["auto"] + list(audio.ACOUSTIC_SPACES)
                acoustic_space = st.selectbox(
                    "Acoustic space",
                    acoustic_options,
                    index=acoustic_options.index(sc.acoustic_space)
                    if sc.acoustic_space in acoustic_options else 0,
                    format_func=lambda value: (
                        f"Auto · {audio.suggest_acoustic_space(acoustic_description).replace('_', ' ').title()}"
                        if value == "auto" else value.replace("_", " ").title()
                    ),
                    help="Auto matches the selected Environment Bible location; voices use a local procedural impulse response.",
                )
                ac1, ac2, ac3, ac4 = st.columns(4)
                audio_lead_in = ac1.slider(
                    "J-cut lead-in (s)", 0.0, 2.0, float(sc.audio_lead_in_sec), 0.05,
                    help="Bring this scene's voice into the previous shot; automatically avoids overlapping prior dialogue.",
                )
                audio_trail_out = ac2.slider(
                    "L-cut trail-out (s)", 0.0, 3.0, float(sc.audio_trail_out_sec), 0.05,
                    help="Leave room for this scene's voice/reverb to carry across the next cut.",
                )
                room_tone_db = ac3.slider(
                    "Room tone level (dB)", -80.0, 0.0, float(sc.room_tone_db), 1.0,
                    help="0 dB selects the subtle automatic bed (-60 dBFS); lower values quiet it further.",
                )
                stereo_pan = ac4.slider("Stereo pan", -1.0, 1.0, float(sc.stereo_pan), 0.05)
                overlay = st.text_input("On-screen text overlay (optional)", sc.overlay_text)
                upl = st.file_uploader("Upload your own image / video for this scene", key=f"tf_{p.id}_upl_{sc.id}_{rev}",
                                       type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "webm", "m4v"])
                notes = st.text_input("Director notes for AI rewrite / enhance (optional)",
                                      placeholder="more tension, show the robot's face, rain at night…")
                b = st.columns(5)
                refresh = b[0].form_submit_button("↻ Refresh scene", disabled=running or not visual_locked,
                                                  width="stretch")
                save = b[1].form_submit_button("💾 Save", type="primary", disabled=running, width="stretch")
                gen = b[2].form_submit_button("🖼️ New image", disabled=running or not visual_locked, width="stretch")
                var = b[3].form_submit_button("🎲 3 variations", disabled=running or not visual_locked,
                                              width="stretch")
                rend = b[4].form_submit_button("🎥 Preview this scene", disabled=running or not visual_locked,
                                               width="stretch")
                b2 = st.columns(4)
                enh = b2[0].form_submit_button("✨ Enhance prompt", disabled=running, width="stretch")
                rew = b2[1].form_submit_button("🤖 Rewrite scene (AI)", disabled=running, width="stretch")
                voi = b2[2].form_submit_button("🔊 Preview voice", disabled=running, width="stretch")
                proc_preview = b2[3].form_submit_button(
                    "🧊 Motion still", disabled=running or video_source != "procedural_3d_2d", width="stretch",
                )
                st.caption("Preview renders only this scene at the current output size. Render the full film afterward to update the export.")
            with st.expander("📚 Match a local vault asset", expanded=False):
                vault_query = sc.stock_query or sc.title or sc.image_prompt
                try:
                    vault_hits = broll_vault.search(vault_query, limit=8)
                except Exception as exc:
                    vault_hits = []
                    st.error(f"Could not search the local vault: {exc}")
                if vault_hits:
                    selected_hit = st.selectbox(
                        "Local image, icon, or B-roll clip",
                        list(range(len(vault_hits))),
                        format_func=lambda value: (
                            f"{vault_hits[value]['name']} · {vault_hits[value]['kind']}"
                        ),
                        key=f"tf_{p.id}_vault_scene_{sc.id}",
                    )
                    if st.button("Use this local asset", key=f"tf_{p.id}_vault_use_{sc.id}", disabled=running):
                        try:
                            asset_path = broll_vault.copy_to_project(
                                Path(vault_hits[selected_hit]["path"]), p.dir,
                            )
                            st_["upload"] = str(asset_path)
                            st_.pop("locked_image", None)
                            sc.source = "upload"
                            p.set_plan(plan)
                            p.save()
                            _flash(f"Attached local vault asset to Scene {i + 1}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not attach the local vault asset: {exc}")
                else:
                    st.caption("No local match. Add media from Dashboard to search the vault before stock providers.")
            with st.expander("🧩 Ingredients Mixer · multi-reference keyframe", expanded=False):
                saved_ingredients = st_.get("ingredients") or {}
                character_options = [name for name in sc.characters if name]
                object_options = [name for name in sc.objects if name]
                selected_ingredient_characters = st.multiselect(
                    "Characters", character_options,
                    default=[name for name in saved_ingredients.get("characters", character_options)
                             if name in character_options],
                    key=f"tf_{p.id}_ingredients_characters_{sc.id}",
                    disabled=running,
                )
                selected_ingredient_environment = st.checkbox(
                    f"Environment · {sc.environment or 'not assigned'}",
                    value=bool(saved_ingredients.get("environment", bool(sc.environment))),
                    key=f"tf_{p.id}_ingredients_environment_{sc.id}",
                    disabled=running or not sc.environment,
                )
                selected_ingredient_objects = st.multiselect(
                    "Props / objects", object_options,
                    default=[name for name in saved_ingredients.get("objects", object_options)
                             if name in object_options],
                    key=f"tf_{p.id}_ingredients_objects_{sc.id}",
                    disabled=running,
                )
                bible_master = (p.data.get("visualBible") or {}).get("masterReferencePath", "")
                selected_ingredient_style = st.checkbox(
                    "Style reference" + (" · Visual Bible master" if bible_master else " · unavailable"),
                    value=bool(saved_ingredients.get("style", bool(bible_master))),
                    key=f"tf_{p.id}_ingredients_style_{sc.id}",
                    disabled=running or not (bible_master and Path(bible_master).is_file()),
                )
                if st.button(
                    "Save ingredients", key=f"tf_{p.id}_ingredients_save_{sc.id}", disabled=running,
                ):
                    try:
                        filmmaking.save_ingredient_selection(p, sc.id, {
                            "characters": selected_ingredient_characters,
                            "environment": selected_ingredient_environment,
                            "objects": selected_ingredient_objects,
                            "style": selected_ingredient_style,
                        })
                        _flash("Saved multi-reference keyframe ingredients")
                        st.rerun()
                    except (TypeError, ValueError) as exc:
                        st.error(f"Could not save ingredients: {exc}")
                refs_by_role = filmmaking.scene_reference_paths(p, sc)
                st.caption("Saved reference roles feed the provider-neutral multi-reference request; no generation starts here.")
                for role, paths in refs_by_role.items():
                    if paths:
                        st.markdown(f"**{role.title()} references**")
                        ref_cols = st.columns(min(4, len(paths)))
                        for ref_index, ref_path in enumerate(paths[:4]):
                            with ref_cols[ref_index % len(ref_cols)]:
                                st.image(str(ref_path), caption=ref_path.name, width="stretch")
            current_image = st_.get("locked_image") or st_.get("image")
            with st.expander("🩹 Surgical ComfyUI scene edit", expanded=False):
                edit_prompt = st.text_input(
                    "Edit only this scene frame",
                    key=f"tf_{p.id}_surgical_prompt_{sc.id}",
                    placeholder="Change the lighting to dawn while preserving the subject and composition",
                )
                st.caption("Uses the selected FLUX Kontext / Qwen-Image-Edit exported workflow and preserves the original "
                           "frame. Review the result, then render this scene to update its clip.")
                mask_path = st_.get("keyframe_region_mask", "")
                if current_image and Path(current_image).is_file():
                    with PILImage.open(current_image) as source_image:
                        mask_width, mask_height = source_image.size
                    st.caption("Region mask editor · white pixels are the inpaint/edit region.")
                    mx, my, mw, mh = st.columns(4)
                    mask_left = mx.slider("Left %", 0, 99, 20, key=f"tf_{p.id}_mask_x_{sc.id}", disabled=running)
                    mask_top = my.slider("Top %", 0, 99, 20, key=f"tf_{p.id}_mask_y_{sc.id}", disabled=running)
                    mask_w = mw.slider("Width %", 1, 100, 30, key=f"tf_{p.id}_mask_w_{sc.id}", disabled=running)
                    mask_h = mh.slider("Height %", 1, 100, 30, key=f"tf_{p.id}_mask_h_{sc.id}", disabled=running)
                    region_mask = PILImage.new("L", (mask_width, mask_height), 0)
                    draw = ImageDraw.Draw(region_mask)
                    x0 = int(mask_width * mask_left / 100)
                    y0 = int(mask_height * mask_top / 100)
                    x1 = min(mask_width - 1, x0 + max(1, int(mask_width * mask_w / 100)))
                    y1 = min(mask_height - 1, y0 + max(1, int(mask_height * mask_h / 100)))
                    draw.rectangle((x0, y0, x1, y1), fill=255)
                    st.image(region_mask, caption="Binary edit mask preview", width=220)
                    if st.button(
                        "Save binary mask beside scene", key=f"tf_{p.id}_mask_save_{sc.id}", disabled=running,
                    ):
                        mask_target = p.scene_dir(sc.id) / "keyframe_region_mask.png"
                        advanced_features.create_binary_region_mask(
                            mask_width, mask_height, mask_left, mask_top, mask_w, mask_h, mask_target,
                        )
                        st_["keyframe_region_mask"] = str(mask_target)
                        p.settings["advanced_object_edit_mask_path"] = str(mask_target)
                        p.save()
                        _flash("Saved binary inpaint mask")
                        st.rerun()
                    if mask_path and Path(mask_path).is_file():
                        st.caption(f"Active mask: {Path(mask_path).name}")
                if st.button(
                    "Run surgical edit", key=f"tf_{p.id}_surgical_run_{sc.id}",
                    disabled=running or not (current_image and Path(current_image).is_file()
                                             and p.settings.get("comfyui_edit_workflow_json")
                                             and edit_prompt.strip()),
                ):
                    workflow_path = Path(p.settings["comfyui_edit_workflow_json"])
                    preset = p.settings.get("comfyui_edit_preset", "flux_kontext_edit")
                    target = p.scene_dir(sc.id) / (
                        "surgical_edit_" + comfyui_bridge.content_key(
                            current_image, workflow_path, preset, edit_prompt, mask_path or "",
                        )[:20] + ".png"
                    )

                    def edit_scene(project, event):
                        result = comfyui_bridge.generate_surgical_edit(
                            str(project.settings.get("comfyui_url", "")), preset, workflow_path,
                            Path(current_image), edit_prompt, target, should_cancel=event.is_set,
                            allow_remote=bool(project.settings.get("allow_remote_comfy", False)),
                            mask_image=Path(mask_path) if mask_path and Path(mask_path).is_file() else None,
                        )
                        advanced_features.create_edit_version(
                            project, sc.id, Path(current_image), "keyframe_inpaint", edit_prompt,
                            output=target, mask_path=Path(mask_path) if mask_path else None,
                        )
                        with project.lock:
                            project.state(sc.id)["locked_image"] = str(result)
                            project.state(sc.id)["surgical_edit"] = {
                                "preset": preset, "prompt": edit_prompt, "image": str(result),
                            }
                        project.save()

                    if jobs.MANAGER.start_task(p, "comfyui_edit", edit_scene):
                        st.session_state[f"tf_was_running_{p.id}"] = True
                        st.rerun()
                    st.warning("Another job is already running for this project.")
            if refresh or save or gen or var or rend or enh or rew or voi or proc_preview:
                parsed_proc_props = None
                if video_source == "procedural_3d_2d":
                    try:
                        parsed_proc_props = json.loads(procedural_props_text or "{}")
                        if not isinstance(parsed_proc_props, dict):
                            raise ValueError("Template props must be a JSON object.")
                        if model_uploads:
                            parsed_proc_props["modelUrl"] = jobs.save_procedural_model(
                                p, [(upload.name, upload.getvalue()) for upload in model_uploads]
                            )
                    except (json.JSONDecodeError, OSError, ValueError) as error:
                        _flash(f"Invalid procedural props: {error}", "error")
                        return
                elif video_source in ("manim_math", "blender_3d"):
                    parsed_proc_props = dict(worker_props)
                    if model_uploads:
                        try:
                            parsed_proc_props["modelUrl"] = jobs.save_procedural_model(
                                p, [(upload.name, upload.getvalue()) for upload in model_uploads]
                            )
                        except (OSError, ValueError) as error:
                            _flash(f"Invalid worker model upload: {error}", "error")
                            return
                st.session_state["tf_open_scene"] = sc.id
                sc.title, sc.source, sc.duration, sc.narration = title, source, float(duration), narration
                sc.chapter = chapter.strip() or "Chapter 1"
                sc.purpose = purpose
                sc.characters = selected_characters
                sc.environment = environment
                sc.objects = selected_objects
                sc.camera_position = camera_position
                sc.depth_of_field = depth_of_field
                sc.generation_method = generation_method
                sc.background_activity = background_activity
                sc.movement_direction = movement_direction
                sc.opening_frame = opening_frame
                sc.ending_frame = ending_frame
                sc.screenplay_heading, sc.subtext = screenplay_heading, subtext
                sc.dramatic_pause_sec = float(dramatic_pause)
                sc.continuity_mode, sc.eyeline_direction = continuity_mode, eyeline
                sc.world_state_tags = [value.strip() for value in world_state_tags.split(",") if value.strip()]
                sc.world_state_clears = [value.strip() for value in world_state_clears.split(",") if value.strip()]
                sc.required_references = required_references
                sc.dialogue = planner.Scene(dialogue=dialogue).dialogue
                sc.image_prompt, sc.negative_prompt, sc.stock_query, sc.video_prompt = image_prompt, negative, stock_q, video_prompt
                sc.video_source, sc.motion_preset = video_source, motion_preset
                sc.depth_intensity, sc.depth_dof = depth_intensity, float(depth_dof)
                sc.procedural_template = procedural_template
                if parsed_proc_props is not None:
                    sc.procedural_props = parsed_proc_props
                sc.camera_move, sc.shot_type, sc.camera_angle, sc.lighting = cam, shot, angle, light
                sc.atmosphere, sc.color_grade, sc.animation, sc.transition = atmo, grade, anim, trans
                sc.music_cue, sc.sfx, sc.ambience, sc.overlay_kind, sc.overlay_text = cue, sfx, amb, okind, overlay
                sc.acoustic_space = acoustic_space
                sc.audio_lead_in_sec, sc.audio_trail_out_sec = audio_lead_in, audio_trail_out
                sc.room_tone_db, sc.stereo_pan = room_tone_db, stereo_pan
                if upl is not None:
                    st_["upload"] = _save_upload(p, upl, f"scenes/{sc.id}", f"upload_{int(time.time())}")
                    sc.source = "upload"
                    st_.pop("locked_image", None)
                if enh:
                    with st.spinner("Enhancing prompt…"):
                        try:
                            sc.image_prompt = planner.enhance_prompt(sc.image_prompt + (f". {notes}" if notes else ""),
                                                                     p.settings["style"], log=p.log)
                        except Exception as e:  # noqa: BLE001
                            _flash(f"Enhance failed: {e}", "error")
                if rew:
                    with st.spinner("The AI director is rewriting this scene…"):
                        try:
                            new = planner.regenerate_scene(plan, i, p.settings["style"], p.settings["scene_duration"],
                                                           p.settings["language"], notes, log=p.log)
                            plan.scenes[i] = new
                        except Exception as e:  # noqa: BLE001
                            _flash(f"Rewrite failed: {e}", "error")
                if gen:
                    st_["seed"] = random.randint(1, 2 ** 31 - 1)
                    st_.pop("locked_image", None)
                    if sc.source in ("upload", "stock_video"):
                        sc.source = "original_motion"
                if refresh:
                    st_["seed"] = random.randint(1, 2 ** 31 - 1)
                    st_.pop("locked_image", None)
                    st_.pop("ai_video_fp", None)
                    st_.pop("ai_video", None)
                    sc.source = "original_motion"
                    p.data["outputs"] = {}
                    p.data.pop("visual_qa", None)
                p.set_plan(plan)
                p.save()
                if refresh:
                    jobs.MANAGER.start_render(p, [sc.id], assemble=False)
                    st.session_state[f"tf_was_running_{p.id}"] = True
                elif gen:
                    jobs.MANAGER.start_render(p, [sc.id], assemble=False, assets_only=True)
                    st.session_state[f"tf_was_running_{p.id}"] = True
                elif var:
                    jobs.MANAGER.start_task(p, "variations", lambda pr, ev, sid=sc.id: jobs.generate_variations(
                        pr, next(s for s in pr.plan.scenes if s.id == sid), 3, pr.log))
                    st.session_state[f"tf_was_running_{p.id}"] = True
                elif rend:
                    jobs.MANAGER.start_render(p, [sc.id], assemble=False)
                    st.session_state[f"tf_was_running_{p.id}"] = True
                elif voi:
                    with st.spinner("Synthesising voice…"):
                        try:
                            parts = jobs.ensure_voice(p, plan.scenes[i], p.log)
                            p.save()
                            st.session_state[f"tf_voice_{sc.id}"] = [x["path"] for x in parts]
                        except Exception as e:  # noqa: BLE001
                            _flash(f"Voice failed: {e}", "error")
                elif proc_preview:
                    jobs.MANAGER.start_task(
                        p, "procedural_preview",
                        lambda pr, ev, sid=sc.id: jobs.preview_procedural_scene(pr, sid, ev.is_set),
                    )
                    st.session_state[f"tf_was_running_{p.id}"] = True
                elif save:
                    _flash(f"Scene {i + 1} saved")
                st.rerun()
            for vp in st.session_state.get(f"tf_voice_{sc.id}", []):
                if Path(vp).exists():
                    st.audio(vp)
            preview_image = p.scene_dir(sc.id) / f"scene_{i + 1:02d}_procedural_preview.png"
            if preview_image.is_file():
                st.image(str(preview_image), caption="Remotion frame preview", width="stretch")
            m = st.columns(5)
            if m[0].button("⬆️ Up", key=f"tf_{p.id}_up_{sc.id}", disabled=running or i == 0, width="stretch") and i > 0:
                plan.scenes[i - 1], plan.scenes[i] = plan.scenes[i], plan.scenes[i - 1]
                p.set_plan(plan); p.save(); st.rerun()  # noqa: E702
            if m[1].button("⬇️ Down", key=f"tf_{p.id}_dn_{sc.id}", disabled=running or i == len(plan.scenes) - 1,
                           width="stretch") and i < len(plan.scenes) - 1:
                plan.scenes[i + 1], plan.scenes[i] = plan.scenes[i], plan.scenes[i + 1]
                p.set_plan(plan); p.save(); st.rerun()  # noqa: E702
            if m[2].button("⧉ Duplicate", key=f"tf_{p.id}_dupsc_{sc.id}", disabled=running or len(plan.scenes) >= 250,
                           width="stretch") and len(plan.scenes) < 250:
                cp = planner.Scene(**{**sc.model_dump(), "id": planner.uuid.uuid4().hex[:8]})
                plan.scenes.insert(i + 1, cp)
                p.set_plan(plan); p.save(); st.rerun()  # noqa: E702
            if m[3].button("➕ Insert after", key=f"tf_{p.id}_ins_{sc.id}", disabled=running or len(plan.scenes) >= 250,
                           width="stretch") and len(plan.scenes) < 250:
                plan.scenes.insert(i + 1, planner.Scene(title="New scene", narration="", image_prompt=sc.image_prompt,
                                                        chapter=sc.chapter,
                                                        duration=p.settings["scene_duration"]).normalise(
                    p.settings["style"], p.settings["scene_duration"]))
                p.set_plan(plan); p.save(); st.rerun()  # noqa: E702
            if m[4].button("🗑️ Delete", key=f"tf_{p.id}_delsc_{sc.id}", disabled=running or len(plan.scenes) <= 1,
                           width="stretch") and len(plan.scenes) > 1:
                plan.scenes.pop(i)
                p.set_plan(plan); p.save(); st.rerun()  # noqa: E702
            _video_generation_panel(p, sc, running)
            _scene_foley_panel(p, sc, running)


def _scene_foley_panel(p: jobs.Project, scene: planner.Scene, running: bool) -> None:
    state = p.state(scene.id)
    with st.expander("🔊 Clip-synced Foley", expanded=False):
        clip = next(
            (Path(raw) for raw in (
                state.get("clip"), state.get("hero_clip"), scene.hero_clip, state.get("flow_manual_clip")
            ) if raw and Path(raw).is_file()),
            None,
        )
        if clip:
            st.caption(f"Source clip: {clip.name}")
        else:
            st.info("Render this scene or attach a hero clip before generating synchronized Foley.")
        if not config.secret("MMAUDIO_URL"):
            st.caption("Configure MMAUDIO_URL to an explicitly enabled loopback service.")
        if st.button(
            "Generate Synced Foley SFX",
            key=f"tf_{p.id}_{scene.id}_synced_foley",
            disabled=running or clip is None or not config.secret("MMAUDIO_URL"),
        ):
            if jobs.MANAGER.start_task(
                p, "scene_foley",
                lambda project, _event, sid=scene.id: jobs.generate_scene_foley(project, sid, project.log),
            ):
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
            st.warning("Another background job is already running.")
        stem = state.get("synced_foley_path")
        if stem and Path(stem).is_file():
            st.audio(stem)
            st.caption("This cached stem is mixed beneath dialogue and music on the next render.")


def _visual_bible_panel(p: jobs.Project, running: bool) -> None:
    bible = jobs.ensure_visual_bible(p)
    st.markdown("#### 🎨 Generate & Lock Visual Bible")
    st.caption("Set one visual mode, locked style prefix, negative prompt, and project seed. Generate a master style "
               "reference and character sheets, review them, then approve before batch scene images use them.")
    with st.expander("🧑 Optional face-identity QA & deterministic retry gate", expanded=False):
        setting(
            p, "face_identity_qa", "toggle", "Verify generated faces against local Character Bible references",
            help="Uses InsightFace Buffalo_L only when installed locally with weights already present; no model downloads.",
        )
        if p.settings.get("face_identity_qa", False):
            id_col, retry_col = st.columns(2)
            with id_col:
                setting(p, "min_face_similarity", "slider", "Minimum cosine similarity",
                        min_value=0.0, max_value=1.0, step=0.01)
            with retry_col:
                setting(p, "max_identity_retries", "slider", "Deterministic rerolls", min_value=0,
                        max_value=5, step=1)
            status = jobs.quality.face_identity_status(True)
            (st.success if status["available"] else st.info)(f"{status['state']}: {status['detail']}")
        setting(
            p, "vision_critic_qa", "toggle", "Opt in to local Ollama Vision Critic QA",
            help="Sends scene stills only to the loopback Ollama service and uses already-installed vision models.",
        )
        if p.settings.get("vision_critic_qa", False):
            try:
                local_models = audio.local_ai.ollama_installed_models()
                if local_models:
                    options = local_models
                    setting(
                        p, "ollama_vision_model", "select", "Installed Ollama vision model",
                        options=options,
                    )
                else:
                    st.info("No Ollama models are installed locally; install one yourself before opting in.")
            except (OSError, RuntimeError, ValueError) as exc:
                st.info(f"Local Vision Critic unavailable: {exc}")
    revision = f"{p.data.get('rev', 0)}_{p.data.get('visualBibleRevision', 0)}"
    modes = ["stylized_3d", "stylized_2d", "cinematic_doc"]
    mode_labels = {"stylized_3d": "Stylized 3D", "stylized_2d": "Stylized 2D",
                   "cinematic_doc": "Cinematic documentary"}
    with st.form(f"tf_{p.id}_visual_bible_{revision}"):
        mode = st.selectbox("Visual mode", modes, index=modes.index(bible["visualMode"]),
                            format_func=lambda value: mode_labels[value])
        prefix = st.text_area("Locked style prefix", bible.get("stylePrefix", ""), height=90,
                              help="Lighting, lens, texture, and palette guidance repeated on each scene prompt.")
        negative = st.text_area("Global negative prompt", bible.get("globalNegativePrompt", ""), height=60)
        seed_base = st.number_input("Project seed", min_value=0, max_value=2 ** 31 - 2,
                                    value=int(bible["seedBase"]), step=1)
        save_draft = st.form_submit_button("Save Visual Bible draft", disabled=running)
        generate = st.form_submit_button("Generate Visual Bible references", type="primary", disabled=running)
    if save_draft or generate:
        changed = (mode != bible["visualMode"] or prefix != bible.get("stylePrefix", "")
                   or negative != bible.get("globalNegativePrompt", "")
                   or int(seed_base) != int(bible["seedBase"]))
        bible.update(visualMode=mode, stylePrefix=prefix, globalNegativePrompt=negative, seedBase=int(seed_base))
        if changed:
            bible["approved"] = False
        p.data["visualBibleRevision"] = int(p.data.get("visualBibleRevision", 0)) + 1
        p.save()
        if generate:
            jobs.MANAGER.start_task(p, "visual_bible",
                                    lambda project, _event: jobs.generate_visual_bible(project, project.log))
            st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()

    bible = jobs.ensure_visual_bible(p)
    master = bible.get("masterReferencePath", "")
    master_ready = bool(master and Path(master).is_file())
    chars_ready = all(not item.get("name") or (item.get("referenceImagePath")
                      and Path(item["referenceImagePath"]).is_file()) for item in bible.get("characters", []))
    refs_current = bible.get("generatedFingerprint") == jobs.visual_bible_fingerprint(bible)
    if master_ready:
        st.image(master, caption="Master style reference", width="stretch")
    if bible.get("characters"):
        columns = st.columns(min(4, len(bible["characters"])))
        for index, character in enumerate(bible["characters"]):
            with columns[index % len(columns)]:
                path = character.get("referenceImagePath", "")
                if path and Path(path).is_file():
                    st.image(path, caption=character.get("name", "Character"), width="stretch")
                else:
                    st.caption(f"{character.get('name', 'Character')}: reference not generated")
    if bible.get("approved"):
        st.success("Visual Bible approved and locked. Its prefix, seed, and available references will be used for scene images.")
    elif master_ready and chars_ready and refs_current:
        if st.button("✅ Approve & Lock Visual Bible", key=f"tf_{p.id}_visual_bible_approve", disabled=running):
            bible["approved"] = True
            p.data["visualBibleRevision"] = int(p.data.get("visualBibleRevision", 0)) + 1
            p.save()
            st.rerun()
    elif master_ready and chars_ready:
        st.warning("Visual Bible settings changed since these references were generated. Regenerate references before approval.")
    if master_ready and st.button("🔁 Regenerate Visual Bible references", key=f"tf_{p.id}_visual_bible_regen",
                                  disabled=running):
        bible["seedBase"] = (int(bible["seedBase"]) + 7919) % (2 ** 31 - 1) or 1
        bible["approved"] = False
        p.data["visualBibleRevision"] = int(p.data.get("visualBibleRevision", 0)) + 1
        p.save()
        jobs.MANAGER.start_task(p, "visual_bible",
                                lambda project, _event: jobs.generate_visual_bible(project, project.log, regenerate=True))
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()


def _channel_library_panel(p: jobs.Project, running: bool) -> None:
    name = str(p.settings.get("channel_name", "")).strip()
    with st.expander("🎨 Channel Asset Library & Series Memory", expanded=False):
        if not name:
            st.info("Set a Channel Name in Create before saving or loading reusable channel assets.")
        else:
            history = jobs.load_series_history(name)
            st.caption(f"Library: {jobs.channel_dir(name) / 'library.json'} · "
                       f"series memory: {len(history)} completed project(s), last 25 injected during planning.")
            save_col, load_col = st.columns(2)
            if save_col.button("Save Visual Bible, palette & voice", key=f"tf_{p.id}_lib_save",
                               disabled=running or not p.plan):
                try:
                    path = jobs.save_project_channel_library(p)
                    _flash(f"Saved channel assets to {path}")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not save channel assets: {exc}")
            if load_col.button("Load channel assets into project", key=f"tf_{p.id}_lib_load",
                               disabled=running):
                try:
                    if jobs.apply_channel_library(p):
                        _flash("Channel assets loaded and saved to project state")
                        st.rerun()
                    else:
                        st.warning("No Visual Bible is saved for this channel yet.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not load channel assets: {exc}")
            lut_upload = st.file_uploader(
                "Add a channel 3D LUT (.cube)", type=["cube"], key=f"tf_{p.id}_channel_lut",
                disabled=running,
            )
            if lut_upload is not None and st.button("Save LUT to channel library", disabled=running):
                try:
                    lut = jobs.save_channel_lut(name, lut_upload.name, lut_upload.getvalue())
                    p.settings["lut_path"] = lut["path"]
                    st.session_state[f"tf_{p.id}_lut_choice"] = (
                        f"Channel · {lut['name']} [{Path(lut['path']).stem[-6:]}]"
                    )
                    p.save()
                    _flash(f"Saved and selected LUT: {lut['name']}")
                    st.rerun()
                except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not save 3D LUT: {exc}")
            if history:
                st.dataframe([{"Title": item.get("title", ""), "Topic": item.get("topic", ""),
                               "Opening hook": item.get("opening_hook", "")} for item in history[-5:]],
                             hide_index=True, width="stretch")


def _style_reference_panel(p: jobs.Project, running: bool) -> None:
    with st.expander("🧭 Screenshot-to-Original-Style Extractor", expanded=False):
        st.caption("Upload 1–3 references. Gemini derives broad visual qualities and invents an original identity; "
                   "it is instructed not to reproduce characters, logos, or distinctive compositions.")
        uploads = st.file_uploader("Reference screenshots", type=["png", "jpg", "jpeg", "webp"],
                                   accept_multiple_files=True, key=f"tf_{p.id}_style_refs",
                                   disabled=running)
        if st.button("Extract original Visual Bible", key=f"tf_{p.id}_extract_style",
                     disabled=running or not uploads):
            saved = []
            try:
                if not 1 <= len(uploads) <= 3:
                    raise ValueError("Choose one to three screenshots.")
                for index, upload in enumerate(uploads):
                    saved.append(Path(_save_upload(p, upload, "style_references", f"reference_{index + 1}")))
                extracted = images.extract_original_style(saved)
                bible = jobs.ensure_visual_bible(p)
                bible["stylePrefix"] = ". ".join(str(extracted.get(key, "")).strip() for key in
                                                 ("art_medium", "lighting", "style_prefix") if extracted.get(key))
                bible["globalNegativePrompt"] = str(extracted.get("global_negative_prompt") or
                                                    jobs.VISUAL_BIBLE_NEGATIVE)
                bible["styleExtraction"] = extracted
                bible["approved"] = False
                character = extracted.get("original_character") or {}
                if isinstance(character, dict) and character.get("name"):
                    bible["characters"] = (bible.get("characters") or []) + [{
                        "id": re.sub(r"[^a-z0-9]+", "-", str(character["name"]).lower()).strip("-"),
                        "name": str(character["name"]), "look": str(character.get("description", "")),
                    }]
                palette = extracted.get("palette") or []
                palette_keys = ("brand_primary_color", "brand_secondary_color", "brand_accent_color")
                for key, color in zip(palette_keys, palette):
                    if re.fullmatch(r"#[0-9A-Fa-f]{6}", str(color)):
                        p.settings[key] = color
                p.data["visualBible"] = bible
                p.data["visualBibleRevision"] = int(p.data.get("visualBibleRevision", 0)) + 1
                p.save()
                st.success("Original style extracted. Review it, then approve and lock the Visual Bible.")
                st.json(extracted)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Style extraction failed: {exc}")


def _video_generation_panel(p: jobs.Project, scene: planner.Scene, running: bool) -> None:
    state = p.state(scene.id)
    with st.expander("🎥 AI video generation · candidates & versions", expanded=False):
        manager = video_generation.VideoGenerationManager()
        discovered = manager.discover(p.settings, allow_network=False)
        if st.button(
            "Refresh hosted video model capabilities",
            key=f"tf_{p.id}_{scene.id}_video_refresh_models",
            disabled=running,
            help="Refreshes OpenRouter's public video-model catalogue; it does not submit a generation request.",
        ):
            def refresh_video_models(project, _event):
                models = video.video_models(force=True)
                project.log(f"Video model catalogue refreshed: {len(models)} compatible model entries.")
                if not models:
                    raise video.VideoGenError("No compatible hosted video models were returned.")

            if jobs.MANAGER.start_task(p, "video_model_discovery", refresh_video_models):
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
            st.warning("Another background job is already running for this project.")
        st.caption("After discovery, choose a model ID in Render & Export → Paid / hosted video controls.")
        mode = st.selectbox(
            "Generation mode",
            list(video_generation.GenerationMode),
            format_func=lambda value: value.value.replace("_", " ").title(),
            key=f"tf_{p.id}_{scene.id}_video_mode",
            disabled=running,
        )
        preset = st.selectbox(
            "Cinematic prompt preset",
            list(CINEMATIC_VIDEO_PRESETS),
            key=f"tf_{p.id}_{scene.id}_video_preset",
            disabled=running,
        )
        style_name, palette = CINEMATIC_VIDEO_PRESETS[preset]
        base_prompt = st.text_area(
            "Scene and motion prompt",
            value=" ".join(filter(None, (
                scene.video_prompt or scene.image_prompt or scene.title,
                f"Subject: {scene.subject}." if scene.subject else "",
                f"Action: {scene.action}." if scene.action else "",
                f"Environment: {scene.environment}." if scene.environment else "",
            ))),
            height=82,
            key=f"tf_{p.id}_{scene.id}_video_prompt",
            disabled=running,
        )
        negative = st.text_input(
            "Negative prompt",
            value=scene.negative_prompt or str(p.settings.get("negative_global", "")),
            key=f"tf_{p.id}_{scene.id}_video_negative",
            disabled=running,
        )
        row1 = st.columns(4)
        aspect_options = ["16:9", "9:16", "1:1", "21:9", "4:5"]
        project_width, project_height = cinema.normalize_aspect(str(p.settings.get("aspect", "16:9")))
        project_aspect = f"{project_width}:{project_height}"
        if project_aspect not in aspect_options:
            project_aspect = "16:9"
        duration = row1[0].number_input(
            "Duration (seconds)", min_value=1.0, max_value=60.0, step=0.5,
            value=float(min(60.0, max(1.0, scene.duration or 5.0))),
            key=f"tf_{p.id}_{scene.id}_video_duration", disabled=running,
        )
        resolution = row1[1].selectbox(
            "Resolution", ["360p", "480p", "720p", "768p", "1080p", "2K", "4K"],
            index=["360p", "480p", "720p", "768p", "1080p", "2K", "4K"].index(
                p.settings.get("ai_video_res", "720p")
                if p.settings.get("ai_video_res", "720p") in
                ["360p", "480p", "720p", "768p", "1080p", "2K", "4K"] else "720p"
            ),
            key=f"tf_{p.id}_{scene.id}_video_resolution", disabled=running,
        )
        aspect = row1[2].selectbox(
            "Aspect ratio", aspect_options,
            index=aspect_options.index(project_aspect),
            key=f"tf_{p.id}_{scene.id}_video_aspect", disabled=running,
        )
        fps = row1[3].selectbox(
            "Frame rate", [24, 30, 60], index=0,
            key=f"tf_{p.id}_{scene.id}_video_fps", disabled=running,
        )
        row2 = st.columns(4)
        camera = row2[0].selectbox(
            "Camera movement", list(cinema.CAMERA_MOVES), index=list(cinema.CAMERA_MOVES).index(
                scene.camera_move if scene.camera_move in cinema.CAMERA_MOVES else "Static (locked off)"
            ), key=f"tf_{p.id}_{scene.id}_video_camera", disabled=running,
        )
        shot = row2[1].selectbox(
            "Shot size", cinema.SHOT_TYPES,
            index=cinema.SHOT_TYPES.index(scene.shot_type if scene.shot_type in cinema.SHOT_TYPES else "Wide establishing"),
            key=f"tf_{p.id}_{scene.id}_video_shot", disabled=running,
        )
        angle = row2[2].selectbox(
            "Camera angle", cinema.CAMERA_ANGLES,
            index=cinema.CAMERA_ANGLES.index(scene.camera_angle if scene.camera_angle in cinema.CAMERA_ANGLES else "Eye level"),
            key=f"tf_{p.id}_{scene.id}_video_angle", disabled=running,
        )
        lens = row2[3].text_input(
            "Lens characteristics", value=scene.lens or "35mm cinematic lens",
            key=f"tf_{p.id}_{scene.id}_video_lens", disabled=running,
        )
        row3 = st.columns(4)
        lighting = row3[0].selectbox(
            "Lighting", cinema.LIGHTING,
            index=cinema.LIGHTING.index(scene.lighting if scene.lighting in cinema.LIGHTING else "Golden hour"),
            key=f"tf_{p.id}_{scene.id}_video_lighting", disabled=running,
        )
        weather = row3[1].text_input(
            "Weather", value="", placeholder="e.g. fine rain, drifting snow",
            key=f"tf_{p.id}_{scene.id}_video_weather", disabled=running,
        )
        time_of_day = row3[2].text_input(
            "Time of day", value="", placeholder="e.g. blue hour",
            key=f"tf_{p.id}_{scene.id}_video_time", disabled=running,
        )
        intensity = row3[3].slider(
            "Motion intensity", 0.0, 1.0, 0.5, 0.05,
            key=f"tf_{p.id}_{scene.id}_video_intensity", disabled=running,
        )
        row4 = st.columns(3)
        environment_motion = row4[0].text_input(
            "Environment motion", value="", placeholder="e.g. wind moves leaves",
            key=f"tf_{p.id}_{scene.id}_video_environment", disabled=running,
        )
        seed_text = row4[1].text_input(
            "Random seed (optional)", value="", placeholder="leave blank for random",
            key=f"tf_{p.id}_{scene.id}_video_seed", disabled=running,
        )
        routing = row4[2].selectbox(
            "Provider routing", ["free", "automatic", "premium"],
            format_func=lambda value: {
                "free": "Free: local or currently zero-priced model",
                "automatic": "Automatic: free-first; never calls paid",
                "premium": "Premium: approval + both budgets required",
            }[value],
            key=f"tf_{p.id}_{scene.id}_video_routing", disabled=running,
        )
        available_story_refs = filmmaking.scene_reference_paths(p, scene)
        selected_story_roles = st.multiselect(
            "Saved storyboard references to use",
            options=sorted(available_story_refs),
            default=sorted(available_story_refs),
            key=f"tf_{p.id}_{scene.id}_video_saved_reference_roles",
            disabled=running,
            help="Choose which saved Character, Environment, and Object Bible images to send. "
                 "Providers that do not support a selected reference type will be excluded.",
        )
        selected_story_refs = {
            role: available_story_refs[role] for role in selected_story_roles
        }
        file_types = ["png", "jpg", "jpeg", "webp"]
        refs1 = st.columns(2)
        first_upload = refs1[0].file_uploader(
            "First-frame reference (optional)", type=file_types,
            key=f"tf_{p.id}_{scene.id}_video_first", disabled=running,
        )
        last_upload = refs1[1].file_uploader(
            "Last-frame reference (first + last mode)", type=file_types,
            key=f"tf_{p.id}_{scene.id}_video_last", disabled=running,
        )
        refs2 = st.columns(5)
        character_upload = refs2[0].file_uploader(
            "Character reference images", type=file_types, accept_multiple_files=True,
            key=f"tf_{p.id}_{scene.id}_video_character", disabled=running,
        )
        environment_upload = refs2[1].file_uploader(
            "Environment reference images", type=file_types, accept_multiple_files=True,
            key=f"tf_{p.id}_{scene.id}_video_location", disabled=running,
        )
        object_upload = refs2[2].file_uploader(
            "Object / prop references", type=file_types, accept_multiple_files=True,
            key=f"tf_{p.id}_{scene.id}_video_object", disabled=running,
        )
        style_upload = refs2[3].file_uploader(
            "Style reference images", type=file_types, accept_multiple_files=True,
            key=f"tf_{p.id}_{scene.id}_video_style", disabled=running,
        )
        composition_upload = refs2[4].file_uploader(
            "Composition reference images", type=file_types, accept_multiple_files=True,
            key=f"tf_{p.id}_{scene.id}_video_composition", disabled=running,
        )
        source_video = st.file_uploader(
            "Source video (video-to-video / continuation)", type=["mp4", "mov", "mkv", "webm"],
            key=f"tf_{p.id}_{scene.id}_video_source", disabled=running,
        )
        current_scene_clip = scene.hero_clip or state.get("clip", "")
        use_current_clip = st.checkbox(
            "Use the current approved/rendered scene clip as the source video",
            value=False,
            key=f"tf_{p.id}_{scene.id}_video_use_current_clip",
            disabled=running or not (current_scene_clip and Path(current_scene_clip).is_file()),
        )
        requested_reference_types = set(selected_story_refs)
        continuity_frame = state.get("continuity_first_frame", "")
        if (scene.continuity_mode == "extend" and continuity_frame
                and Path(continuity_frame).is_file()):
            requested_reference_types.add("first_frame")
        if first_upload or mode in (
            video_generation.GenerationMode.IMAGE_TO_VIDEO,
            video_generation.GenerationMode.FIRST_FRAME,
            video_generation.GenerationMode.FIRST_LAST_FRAME,
        ):
            requested_reference_types.add("first_frame")
        if last_upload or mode == video_generation.GenerationMode.FIRST_LAST_FRAME:
            requested_reference_types.add("last_frame")
        if character_upload:
            requested_reference_types.add("character")
        if environment_upload:
            requested_reference_types.add("environment")
        if object_upload:
            requested_reference_types.add("object")
        if style_upload:
            requested_reference_types.add("style")
        if composition_upload:
            requested_reference_types.add("composition")
        if source_video or use_current_clip:
            requested_reference_types.add("source_video")
        variations = 1
        if mode == video_generation.GenerationMode.VARIATIONS:
            variations = st.slider(
                "Variation count", 2, 8, 3,
                key=f"tf_{p.id}_{scene.id}_video_variations", disabled=running,
            )
        supported = [(cap, cfg) for cap, cfg in discovered if cap.supports(mode)]
        reference_compatible = [
            (cap, cfg) for cap, cfg in supported
            if requested_reference_types.issubset(cap.reference_types)
        ]
        if supported:
            st.caption("Available for this mode: " + "; ".join(
                f"{cap.display_name} ({cap.provider_id})" +
                (f" — {cap.detail}" if cap.detail else "") for cap, _ in supported
            ))
        else:
            st.warning(
                "No configured workflow/model advertises this mode. Upload a matching ComfyUI API workflow, "
                "or use the manual Flow prompt-pack and MP4 import workflow."
            )
        selected_provider = st.selectbox(
            "Provider", ["automatic"] + [cap.provider_id for cap, _ in supported],
            format_func=lambda value: "Router choice" if value == "automatic" else value,
            key=f"tf_{p.id}_{scene.id}_video_provider", disabled=running or not supported,
        )
        if requested_reference_types and not reference_compatible:
            st.error(
                "No discovered provider supports all selected reference inputs: "
                + ", ".join(sorted(requested_reference_types))
                + ". Remove unsupported references or configure a compatible workflow/model."
            )
        selected_capability = next(
            (cap for cap, _ in reference_compatible if cap.provider_id == selected_provider),
            None,
        )
        if selected_provider != "automatic" and selected_capability is None:
            st.warning(
                "The selected provider cannot accept all requested reference types. "
                "Remove the unsupported references or choose a compatible provider."
            )
        paid_providers = [(cap, cfg) for cap, cfg in reference_compatible if cap.paid]
        selected_is_paid = selected_provider != "automatic" and any(
            cap.provider_id == selected_provider for cap, _ in paid_providers
        )
        estimate = None
        budget_ok = False
        if selected_provider == "automatic":
            eligible_paid = paid_providers
        else:
            eligible_paid = [(cap, cfg) for cap, cfg in paid_providers if cap.provider_id == selected_provider]
        if eligible_paid:
            cap, cfg = eligible_paid[0]
            if cap.provider_id == "openrouter":
                model_data = cfg.get("model")
                estimate = video.estimate_cost(model_data, duration, resolution) if model_data else None
            else:
                try:
                    estimate = float(p.settings.get("remote_comfy_estimate_usd", 0.0))
                except (TypeError, ValueError):
                    estimate = None
            if estimate is not None:
                estimate *= variations
                st.info(f"Estimated total: ${estimate:.3f}. Provider usage may differ from this estimate.")
                daily_usage = cache.usage_today()
                daily_remaining = max(
                    0.0, cache.video_daily_budget()
                    - float(daily_usage.get("video_usd", 0.0) or 0.0)
                    - float(daily_usage.get("video_usd_reserved", 0.0) or 0.0),
                )
                project_remaining = max(
                    0.0, float(p.settings.get("paid_video_budget_usd", 0.0) or 0.0)
                    - float(p.settings.get("paid_video_spent_usd", 0.0) or 0.0),
                )
                budget_ok = estimate <= daily_remaining and estimate <= project_remaining
                st.caption(
                    f"Remaining budgets — daily: ${daily_remaining:.3f}; project: ${project_remaining:.3f}."
                )
                if not budget_ok:
                    st.error("Estimate exceeds the available daily or project budget.")
            else:
                st.warning("The selected paid provider has no known estimate; no paid request can run.")
        if routing == "premium" and not p.settings.get("allow_paid_video", False):
            st.warning("Enable paid hosted video in Render & Export before selecting Premium.")
        if selected_is_paid and routing != "premium":
            st.info("Paid providers are available only in Premium routing; Free and Automatic never call paid services.")
        if routing != "premium" and not any(not cap.paid for cap, _ in reference_compatible):
            st.warning(
                "No compatible local or currently zero-priced hosted provider is available for Free/Automatic. "
                "Configure local ComfyUI, refresh the hosted model catalogue, or use manual Flow."
            )
        paid_approved = st.checkbox(
            "I approve the displayed premium estimate for this generation.",
            value=False, key=f"tf_{p.id}_{scene.id}_video_paid_approval",
            disabled=running or routing != "premium" or estimate is None or not budget_ok
            or not p.settings.get("allow_paid_video", False),
        )
        if routing == "premium":
            has_routed_provider = bool(
                eligible_paid and estimate is not None and estimate > 0 and budget_ok
                and p.settings.get("allow_paid_video", False)
            )
        elif selected_provider == "automatic":
            has_routed_provider = any(not cap.paid for cap, _ in reference_compatible)
        else:
            has_routed_provider = any(
                cap.provider_id == selected_provider and not cap.paid for cap, _ in reference_compatible
            )
        can_generate = bool(
            supported and has_routed_provider and (routing != "premium" or paid_approved)
        )
        generate = st.button(
            "Generate video candidate(s)",
            type="primary",
            key=f"tf_{p.id}_{scene.id}_video_generate",
            disabled=running or not can_generate,
        )

        def queue_video_request(req, route, selected_id, approved):
            state["last_video_request"] = req.model_dump(mode="json")
            state["last_video_routing"] = route
            state["last_video_provider"] = selected_id
            state["last_video_premium_approved"] = False
            p.save()
            return jobs.MANAGER.start_task(
                p, "video_generation",
                lambda project, event: jobs.generate_video_candidates(
                    project, scene.id, req, routing_mode=route,
                    provider_id=selected_id, premium_approved=approved,
                    should_cancel=event.is_set,
                ),
            )

        if generate:
            try:
                def save_ref(upload, name):
                    if upload is None:
                        return None
                    suffix = f"{int(time.time() * 1000)}_{name}"
                    return Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references", suffix))

                first = save_ref(first_upload, "first")
                if first is None:
                    continuity_frame = state.get("continuity_first_frame", "")
                    if (scene.continuity_mode == "extend" and continuity_frame
                            and Path(continuity_frame).is_file()):
                        first = Path(continuity_frame)
                last = save_ref(last_upload, "last")
                chars = list(selected_story_refs.get("character", [])) + [
                    Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references",
                                      f"{int(time.time() * 1000)}_character_{index}"))
                    for index, upload in enumerate(character_upload or [])
                ]
                locations = list(selected_story_refs.get("environment", [])) + [
                    Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references",
                                      f"{int(time.time() * 1000)}_environment_{index}"))
                    for index, upload in enumerate(environment_upload or [])
                ]
                objects = list(selected_story_refs.get("object", [])) + [
                    Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references",
                                      f"{int(time.time() * 1000)}_object_{index}"))
                    for index, upload in enumerate(object_upload or [])
                ]
                styles = [Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references",
                                            f"{int(time.time() * 1000)}_style_{index}"))
                          for index, upload in enumerate(style_upload or [])]
                compositions = [Path(_save_upload(p, upload, f"scenes/{scene.id}/video_references",
                                                  f"{int(time.time() * 1000)}_composition_{index}"))
                                for index, upload in enumerate(composition_upload or [])]
                source_path = None
                if source_video is not None:
                    source_path = Path(_save_upload(
                        p, source_video, f"scenes/{scene.id}/video_references",
                        f"{int(time.time() * 1000)}_source",
                    ))
                elif use_current_clip and current_scene_clip and Path(current_scene_clip).is_file():
                    source_path = Path(current_scene_clip)
                if mode in (video_generation.GenerationMode.FIRST_FRAME,
                            video_generation.GenerationMode.IMAGE_TO_VIDEO) and first is None:
                    fallback = state.get("locked_image") or state.get("image")
                    first = Path(fallback) if fallback and Path(fallback).is_file() else None
                if mode == video_generation.GenerationMode.FIRST_LAST_FRAME and first is None:
                    fallback = state.get("locked_image") or state.get("image")
                    first = Path(fallback) if fallback and Path(fallback).is_file() else None
                seed = int(seed_text) if seed_text.strip() else None
                refs = video_generation.ReferenceImages(
                    first_frame=first, last_frame=last, character=chars,
                    environment=locations, object=objects, style=styles,
                    composition=compositions, source_video=source_path,
                )
                request = video_generation.VideoGenerationRequest(
                    mode=mode,
                    prompt=base_prompt,
                    negative_prompt=negative,
                    duration=float(duration),
                    resolution=resolution,
                    aspect_ratio=aspect,
                    fps=int(fps),
                    camera_movement=camera,
                    shot_size=shot,
                    camera_angle=angle,
                    camera_position=scene.camera_position,
                    lens=lens,
                    depth_of_field=scene.depth_of_field,
                    lighting=lighting,
                    weather=weather,
                    time_of_day=time_of_day,
                    subject_action=scene.action,
                    environment_motion=environment_motion,
                    background_activity=scene.background_activity,
                    movement_direction=scene.movement_direction,
                    opening_frame=scene.opening_frame,
                    ending_frame=scene.ending_frame,
                    motion_intensity=float(intensity),
                    visual_style=style_name,
                    colour_palette=palette,
                    seed=seed,
                    references=refs,
                    variations=int(variations),
                )
                requested_provider = "" if selected_provider == "automatic" else selected_provider
                if routing == "premium" and not paid_approved:
                    st.error("Premium generation needs explicit approval of the estimate.")
                else:
                    if mode == video_generation.GenerationMode.VARIATIONS and request.seed is None:
                        request = request.model_copy(update={"seed": random.randint(1, 2 ** 31 - variations)})
                    started = queue_video_request(request, routing, requested_provider, paid_approved)
                    if started:
                        st.session_state[f"tf_was_running_{p.id}"] = True
                        st.rerun()
                    else:
                        st.warning("Another background job is already running for this project.")
            except (TypeError, ValueError, OSError) as exc:
                st.error(f"Video request is invalid: {exc}")
        previous_job = p.data.get("job") or {}
        saved_request = state.get("last_video_request")
        if (saved_request and previous_job.get("kind") == "video_generation"
                and previous_job.get("status") in ("interrupted", "error", "cancelled")):
            st.warning("The last video-generation job did not finish. Its request and completed candidates are saved.")
            if st.button(
                "Retry / resume last video request",
                key=f"tf_{p.id}_{scene.id}_video_retry",
                disabled=running,
            ):
                try:
                    retry_request = video_generation.VideoGenerationRequest.model_validate(saved_request)
                    retry_route = str(state.get("last_video_routing", "free"))
                    retry_provider = str(state.get("last_video_provider", ""))
                    if retry_route == "premium" and not paid_approved:
                        st.error("Premium retry requires fresh explicit approval of the current estimate.")
                    else:
                        started = queue_video_request(
                            retry_request, retry_route, retry_provider, paid_approved,
                        )
                        if started:
                            st.session_state[f"tf_was_running_{p.id}"] = True
                            st.rerun()
                        else:
                            st.warning("Another background job is already running for this project.")
                except (TypeError, ValueError, OSError) as exc:
                    st.error(f"Saved video request is invalid: {exc}")
        versions = state.get("video_versions", [])
        if versions:
            st.markdown("**Candidates and approved versions**")
            comparison = [
                version for version in versions[-4:]
                if version.get("status") != "rejected" and Path(version.get("path", "")).is_file()
            ]
            if len(comparison) > 1:
                st.markdown("**Compare recent candidates**")
                columns = st.columns(min(4, len(comparison)))
                for index, version in enumerate(comparison):
                    with columns[index]:
                        st.caption(
                            f"{version.get('status', 'candidate').title()} · "
                            f"{version.get('provider', 'provider')} · {version.get('created_at', '')}"
                        )
                        st.video(str(version["path"]))
            for version in reversed(versions[-8:]):
                path = Path(version.get("path", ""))
                if not path.is_file():
                    continue
                label = f"{version.get('status', 'candidate').title()} · {version.get('provider', 'provider')} · " \
                        f"{version.get('mode', 'video')} · {version.get('created_at', '')}"
                with st.expander(label, expanded=version.get("status") == "approved"):
                    st.video(str(path))
                    actual_cost = version.get("actual_cost_usd")
                    cost_label = (
                        f"Settled estimate: ${float(version.get('settled_cost_usd', 0.0) or 0.0):.3f} "
                        "(provider did not report actual cost)"
                        if actual_cost is None else f"Actual cost: ${float(actual_cost):.3f}"
                    )
                    st.caption(
                        f"Model: {version.get('model') or 'workflow-defined'} · "
                        f"Seed: {version.get('seed') if version.get('seed') is not None else 'workflow default'} · "
                        f"{cost_label}"
                    )
                    st.code(version.get("prompt", ""), language=None)
                    actions = st.columns(2)
                    if actions[0].button(
                        "Approve / restore as current clip",
                        key=f"tf_{p.id}_{scene.id}_approve_{version.get('id')}", disabled=running,
                    ):
                        try:
                            jobs.approve_video_version(p, scene.id, str(version.get("id")))
                            st.rerun()
                        except (OSError, ValueError) as exc:
                            st.error(f"Could not approve candidate: {exc}")
                    if actions[1].button(
                        "Reject candidate",
                        key=f"tf_{p.id}_{scene.id}_reject_{version.get('id')}", disabled=running,
                    ) and version.get("status") != "rejected":
                        try:
                            jobs.reject_video_version(p, scene.id, str(version.get("id")))
                            st.rerun()
                        except ValueError as exc:
                            st.error(f"Could not reject candidate: {exc}")


def _hero_clips_panel(p: jobs.Project, running: bool) -> None:
    with st.expander("🎞️ Hero Clips Drawer (Free Motion Hook)", expanded=False):
        if not p.plan:
            st.info("Generate a storyboard first.")
            return
        if not any(scene.is_hero_scene for scene in p.plan.scenes):
            jobs.flag_hero_scenes(p.plan)
            p.set_plan(p.plan)
            p.save()
        rows = jobs.hero_beat_rows(p)
        hero_rows = [item for item in rows if item.get("is_hero_scene")]
        prompts = "\n\n".join(re.sub(r"\s+", " ", str(item.get("visual_prompt") or item.get("text") or "")).strip()
                              for item in hero_rows)
        st.caption("Copy the clean hero prompts, then attach any externally generated MP4 to its scene. Imported clips "
                   "are normalized and used in final assembly; the generated scene remains cached for resume.")
        if prompts:
            st.code(prompts, language=None)
        for item in hero_rows:
            index = int(item["scene_index"])
            st.markdown(f"**Hero {index + 1}: {_esc(item.get('title', 'Scene'))}** · "
                        f"{_fmt_time(item['start'])}–{_fmt_time(item['end'])}")
            uploaded = st.file_uploader("Drop an MP4 hero clip here", type=["mp4", "mov", "m4v"],
                                        key=f"tf_{p.id}_hero_upload_{index}", disabled=running)
            if uploaded is not None and st.button("Attach clip", key=f"tf_{p.id}_hero_attach_{index}",
                                                  disabled=running):
                try:
                    path = jobs.attach_hero_clip(p, index, uploaded.getvalue(), uploaded.name)
                    _flash(f"Attached hero clip: {path.name}")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Hero clip import failed: {exc}")
            scene_id = str(item.get("scene_id") or "")
            scene = next((scene for scene in p.plan.scenes if scene.id == scene_id), None)
            if scene and scene.source == "flow_manual":
                if st.button(
                    "Export paired free keyframes + manual Flow pack",
                    key=f"tf_{p.id}_flow_pack_{scene_id}", disabled=running,
                ):
                    if jobs.MANAGER.start_task(
                        p, "flow_manual_pack",
                        lambda project, _event, sid=scene_id:
                        jobs.export_flow_manual_pack(
                            project,
                            next(value for value in project.plan.scenes if value.id == sid),
                            project.log,
                        ),
                    ):
                        st.session_state[f"tf_was_running_{p.id}"] = True
                        st.rerun()
                    st.warning("Another background job is already running for this project.")
                pack_path = p.state(scene_id).get("flow_pack", "")
                if pack_path and Path(pack_path).is_file():
                    st.caption(f"Manual Flow pack ready: {Path(pack_path).name} · browser automation is never used.")
                    st.download_button(
                        "Download manual Flow pack",
                        data=Path(pack_path).read_bytes(),
                        file_name=Path(pack_path).name,
                        mime="application/json",
                        key=f"tf_{p.id}_flow_pack_download_{scene_id}",
                        disabled=running,
                    )
            clip = item.get("hero_clip")
            if clip and Path(clip).is_file():
                st.video(clip)
                picker_key = f"tf_{p.id}_frame_candidates_{scene_id}"
                if st.button(
                    "Find frames in the final 2 seconds",
                    key=f"tf_{p.id}_frame_scan_{scene_id}", disabled=running,
                ):
                    try:
                        candidates = jobs.extract_frame_candidates(
                            Path(clip), p.scene_dir(scene_id) / "frame_picker",
                            last_seconds=2.0, stride_frames=5,
                        )
                        st.session_state[picker_key] = candidates
                    except (OSError, RuntimeError, ValueError) as exc:
                        st.error(f"Could not extract candidate frames: {exc}")
                candidates = st.session_state.get(picker_key) or []
                if candidates:
                    best_index = max(range(len(candidates)), key=lambda idx: candidates[idx]["sharpness"])
                    selected_candidate_index = st.selectbox(
                        "Candidate frame · sharpness score",
                        list(range(len(candidates))),
                        index=best_index,
                        format_func=lambda value: (
                            f"{candidates[value]['timestamp']:.3f}s · "
                            f"sharpness {candidates[value]['sharpness']:.1f}"
                        ),
                        key=f"tf_{p.id}_frame_pick_{scene_id}", disabled=running,
                    )
                    candidate = candidates[selected_candidate_index]
                    st.image(candidate["path"], caption="Preview · brightest sharpness score is preselected")
                    scene_position = next(
                        (pos for pos, current in enumerate(p.plan.scenes) if current.id == scene_id), -1,
                    )
                    next_scene = p.plan.scenes[scene_position + 1] if 0 <= scene_position < len(p.plan.scenes) - 1 else None
                    if next_scene is None:
                        st.caption("Add a following scene to use this as its locked first-frame reference.")
                    elif st.button(
                        f"Use frame for Scene {scene_position + 2} · trim before extend",
                        key=f"tf_{p.id}_frame_apply_{scene_id}", disabled=running,
                    ):
                        try:
                            result = filmmaking.use_trimmed_frame_as_continuity(
                                p, scene_id, next_scene.id, candidate,
                            )
                            st.success(
                                f"Locked {Path(result['first_frame']).name}; active clip is the trimmed derivative. "
                                "The original source clip is preserved."
                            )
                            st.rerun()
                        except (OSError, RuntimeError, TypeError, ValueError) as exc:
                            st.error(f"Could not apply the trim-before-extend frame: {exc}")
                if scene and p.settings.get("comfyui_lipsync_workflow_json"):
                    preset = p.settings.get("comfyui_lipsync_preset", "musetalk_lipsync")
                    lip_key = comfyui_bridge.content_key(
                        clip, p.settings["comfyui_lipsync_workflow_json"], preset,
                        scene.narration, [line.model_dump() for line in scene.dialogue],
                    )[:20]
                    lip_path = p.dir / "hero_clips" / f"lipsync_{lip_key}.mp4"
                    if st.button(
                        "🗣️ Lip-sync hero clip with local workflow",
                        key=f"tf_{p.id}_hero_lipsync_{scene_id}", disabled=running,
                        help="Uses the selected MuseTalk / LatentSync ComfyUI workflow and this scene's synthesized dialogue.",
                    ):
                        workflow = Path(p.settings["comfyui_lipsync_workflow_json"])
                        lipsync_preset = preset

                        def run_lipsync(project, event):
                            current_scene = next(
                                (value for value in project.plan.scenes if value.id == scene_id), None,
                            )
                            if current_scene is None:
                                raise ValueError("Hero scene no longer exists.")
                            parts = jobs.ensure_voice(project, current_scene, project.log)
                            if not parts:
                                raise ValueError("This scene has no generated narration/dialogue to lip-sync.")
                            scene_audio = project.scene_dir(scene_id) / "hero_lipsync_audio.wav"
                            audio_length = max(
                                float(part.get("offset", 0.0)) + float(part.get("duration", 0.0))
                                for part in parts
                            )
                            track = audio.Track(scene_audio, max(0.5, audio_length))
                            for part in parts:
                                track.add(audio.decode(Path(part["path"])), float(part.get("offset", 0.0)))
                            track.write(scene_audio)
                            result = comfyui_bridge.generate_lipsync(
                                str(project.settings.get("comfyui_url", "")), lipsync_preset, workflow,
                                Path(clip), scene_audio, lip_path, should_cancel=event.is_set,
                                allow_remote=bool(project.settings.get("allow_remote_comfy", False)),
                            )
                            current_scene.hero_clip = str(result)
                            project.set_plan(project.plan)
                            project.data.setdefault("scene_state", {}).setdefault(scene_id, {})[
                                "lipsync_original_clip"
                            ] = clip
                            jobs.hero_beat_rows(project)
                            project.save()

                        if jobs.MANAGER.start_task(p, "comfyui_lipsync", run_lipsync):
                            st.session_state[f"tf_was_running_{p.id}"] = True
                            st.rerun()
                        st.warning("Another job is already running for this project.")
                    original_clip = p.state(scene_id).get("lipsync_original_clip")
                    if original_clip and Path(original_clip).is_file() and st.button(
                        "Use original hero clip", key=f"tf_{p.id}_hero_lipsync_reset_{scene_id}", disabled=running,
                    ):
                        scene.hero_clip = str(original_clip)
                        p.set_plan(p.plan)
                        p.save()
                        st.rerun()
                if st.button("Extract Last Frame PNG", key=f"tf_{p.id}_hero_frame_{index}", disabled=running):
                    try:
                        frame = Path(clip).with_name(Path(clip).stem + "_last_frame.png")
                        jobs.extract_hero_last_frame(Path(clip), frame)
                        st.session_state[f"tf_{p.id}_hero_frame_path_{index}"] = str(frame)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not extract last frame: {exc}")
                frame_path = st.session_state.get(f"tf_{p.id}_hero_frame_path_{index}")
                if frame_path and Path(frame_path).is_file():
                    st.image(frame_path, caption="Final frame for continuity reference")
                    with open(frame_path, "rb") as frame_file:
                        st.download_button("Download final frame", frame_file, file_name=Path(frame_path).name,
                                           mime="image/png", key=f"tf_{p.id}_hero_frame_dl_{index}")


def _film_director_panel(p: jobs.Project, running: bool) -> None:
    plan = p.plan
    if not plan or not plan.scenes:
        return
    director_state = p.data.get("film_director") or {}
    with st.expander("🎬 AI Film Director · structured actions & continuity", expanded=False):
        scene_ids = [scene.id for scene in plan.scenes]
        selected_scene_id = st.selectbox(
            "Direct this shot",
            scene_ids,
            format_func=lambda scene_id: next(
                f"{index + 1}. {scene.title or 'Untitled'}"
                for index, scene in enumerate(plan.scenes) if scene.id == scene_id
            ),
            key=f"tf_{p.id}_director_scene",
            disabled=running,
        )
        instruction = st.text_area(
            "Director instruction",
            placeholder="Make the next scene more suspenseful while preserving the character and location.",
            max_chars=2000,
            key=f"tf_{p.id}_director_instruction",
            disabled=running,
        )
        text_ai_consent = st.checkbox(
            "Allow a configured text-AI provider to draft structured actions. Provider account limits or billing may apply.",
            key=f"tf_{p.id}_director_text_ai_consent",
            disabled=running,
        )
        audit_scene = next((scene for scene in plan.scenes if scene.id == selected_scene_id), None)
        if st.button(
            "Audit narration against visible action",
            key=f"tf_{p.id}_show_dont_tell_audit",
            disabled=running or not text_ai_consent or not (audit_scene and audit_scene.narration.strip()),
        ):
            if jobs.MANAGER.start_task(
                p, "show_dont_tell_audit",
                lambda project, _event, sid=selected_scene_id:
                filmmaking.propose_show_dont_tell_audit(project, sid, project.log),
            ):
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
            st.warning("Another background job is already running for this project.")
        st.caption("This review may send the selected scene text to your configured text-AI provider. "
                   "Suggestions never alter narration until you explicitly approve them.")
        audit = (p.data.get("film_director") or {}).get("show_dont_tell") or {}
        if audit:
            st.markdown(f"**Show-Don't-Tell audit** · {audit.get('model', 'text model')} · {audit.get('status', 'pending')}")
            selected_audit_findings = []
            selected_visual_audit_findings = []
            for finding in audit.get("findings", []):
                with st.container(border=True):
                    choose = st.checkbox(
                        f"Approve tighter narration: {finding.get('rationale', 'Redundant visible description')}",
                        value=False,
                        key=f"tf_{p.id}_showdonttell_{finding.get('id')}",
                        disabled=running or finding.get("status") == "approved",
                    )
                    st.caption("Visible overlap: " + ", ".join(finding.get("visible_overlap", [])))
                    st.markdown("**Proposed narration**")
                    st.write(finding.get("replacement_narration", ""))
                    if finding.get("visual_action_alternative"):
                        st.markdown("**Optional visual/action alternative**")
                        st.write(finding["visual_action_alternative"])
                        apply_visual = st.checkbox(
                            "Apply this visual/action alternative too",
                            value=False,
                            key=f"tf_{p.id}_showdonttell_visual_{finding.get('id')}",
                            disabled=running or finding.get("status") == "approved" or not choose,
                        )
                        if apply_visual:
                            selected_visual_audit_findings.append(str(finding.get("id", "")))
                    if choose:
                        selected_audit_findings.append(str(finding.get("id", "")))
            if not audit.get("findings"):
                st.success("No redundant narration was identified for this scene.")
            if st.button(
                "Approve selected narration edits",
                key=f"tf_{p.id}_showdonttell_approve",
                disabled=running or not selected_audit_findings,
            ):
                try:
                    count = filmmaking.approve_show_dont_tell(
                        p, selected_audit_findings, selected_visual_audit_findings,
                    )
                    _flash(f"Applied {count} manually approved narration edit(s)")
                    st.rerun()
                except (TypeError, ValueError) as exc:
                    st.error(f"Could not approve narration edits: {exc}")
        if st.button(
            "Draft Director actions",
            key=f"tf_{p.id}_director_draft",
            disabled=running or not instruction.strip() or not text_ai_consent,
            type="primary",
        ):
            if jobs.MANAGER.start_task(
                p, "film_director",
                lambda project, _event, text=instruction, sid=selected_scene_id:
                filmmaking.propose_actions(project, text, sid, project.log),
            ):
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
            st.warning("Another background job is already running for this project.")
        st.caption(
            "The Director returns a bounded action plan using the story, shot order, bibles, approved versions "
            "and audio cues. Nothing is applied until you select and approve it. Image/video actions only prepare "
            "prompts; use the existing generation controls separately."
        )

        proposal = director_state.get("latest_proposal") or {}
        if proposal.get("actions"):
            st.markdown(
                f"**Latest proposal** · {proposal.get('model', 'text model')} · "
                f"{proposal.get('status', 'pending')}"
            )
            st.caption(proposal.get("instruction", ""))
            selected_actions = []
            for action in proposal["actions"]:
                action_id = str(action.get("id", ""))
                if not action_id:
                    continue
                label = f"{action.get('type', 'action').replace('_', ' ').title()}: {action.get('title', '')}"
                with st.container(border=True):
                    choose = st.checkbox(
                        label,
                        value=False,
                        key=f"tf_{p.id}_director_action_{proposal.get('id')}_{action_id}",
                        disabled=running or action.get("status") == "approved",
                    )
                    st.caption(action.get("rationale", ""))
                    if action.get("updates"):
                        st.json(action["updates"])
                    if choose:
                        selected_actions.append(action_id)
            if st.button(
                "Approve and apply selected actions",
                key=f"tf_{p.id}_director_apply_{proposal.get('id')}",
                disabled=running or not selected_actions,
            ):
                try:
                    result = filmmaking.apply_actions(p, str(proposal["id"]), selected_actions)
                    _flash(f"Applied {result['applied']} approved Director action(s)")
                    st.rerun()
                except (OSError, TypeError, ValueError) as exc:
                    st.error(f"Could not apply Director actions: {exc}")

        if st.button(
            "Run metadata continuity review",
            key=f"tf_{p.id}_continuity_review",
            disabled=running,
        ):
            try:
                report = filmmaking.analyze_continuity(p)
                p.data.setdefault("film_director", {})["continuity_report"] = report
                p.save()
                st.rerun()
            except ValueError as exc:
                st.error(f"Continuity review failed: {exc}")
        report = (p.data.get("film_director") or {}).get("continuity_report") or {}
        if report:
            findings = report.get("findings") or []
            st.markdown(
                f"**Continuity review:** {len(findings)} finding(s) · "
                f"rule confidence {float(report.get('confidence', 0.0)):.0%}"
            )
            st.caption(
                "Metadata-based review only; it does not recognize faces or determine semantic video continuity. "
                "Use human review for appearance, action and visual match."
            )
            for finding in findings[:30]:
                st.warning(
                    f"{finding.get('scene', 'Project')} · {finding.get('message', '')} "
                    f"({float(finding.get('confidence', 0.0)):.0%}) "
                    f"Next: {finding.get('suggestion', '')}"
                )
            if not findings:
                st.success("No storyboard-metadata continuity warnings were found.")

        target_scene = next((scene for scene in plan.scenes if scene.id == selected_scene_id), None)
        if target_scene is not None:
            index = scene_ids.index(selected_scene_id)
            previous = plan.scenes[index - 1] if index > 0 else None
            previous_state = p.state(previous.id) if previous else {}
            previous_clip = filmmaking.existing_scene_clip(previous, previous_state) if previous else ""
            frame_state = p.state(selected_scene_id)
            if previous is not None and previous_clip and Path(previous_clip).is_file():
                if st.button(
                    "Prepare preceding approved clip's final frame as this shot's reference",
                    key=f"tf_{p.id}_continuity_frame_{selected_scene_id}",
                    disabled=running,
                ):
                    try:
                        frame = filmmaking.use_previous_scene_final_frame(p, selected_scene_id)
                        st.success(f"Saved continuity frame: {frame.name}")
                        st.rerun()
                    except (OSError, RuntimeError, ValueError) as exc:
                        st.error(f"Could not prepare continuity frame: {exc}")
            continuity_frame = frame_state.get("continuity_first_frame", "")
            if continuity_frame and Path(continuity_frame).is_file():
                st.image(continuity_frame, caption="Preceding scene's final frame · available as a video reference")

        alternatives = (p.data.get("film_director") or {}).get("alternatives") or {}
        scene_alternatives = alternatives.get(selected_scene_id) or []
        if scene_alternatives:
            st.markdown("**Approved alternative prompt treatments**")
            for alternative in scene_alternatives:
                st.caption(alternative.get("label", "Alternative"))
                st.code(alternative.get("video_prompt", ""), language=None)
                if st.button(
                    "Use this video prompt",
                    key=f"tf_{p.id}_director_alt_{selected_scene_id}_{alternative.get('id')}",
                    disabled=running,
                ):
                    try:
                        filmmaking.apply_alternative_prompt(
                            p, selected_scene_id, str(alternative.get("id")),
                        )
                        _flash("Alternative prompt applied. Review it before generating a clip.")
                        st.rerun()
                    except (TypeError, ValueError) as exc:
                        st.error(f"Could not apply alternative prompt: {exc}")


def page_storyboard() -> None:
    p = _project()
    plan = p.plan if p else None
    if not plan:
        st.info("Generate a plan in **✨ Create** first.")
        return
    running = _running(p)
    n = len(plan.scenes)
    done = sum(1 for sc in plan.scenes if p.state(sc.id).get("status") == "done")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.markdown(f"### {_esc(plan.title)}")
    c1.caption(plan.logline)
    c2.metric("Scenes", n)
    c3.metric("Est. runtime", _fmt_time(_est_runtime(p, plan)))
    c4.metric("Rendered", f"{done}/{n}")
    if p.settings.get("production_mode") == "cinema_screenplay":
        tier_counts = {tier: sum(1 for scene in plan.scenes if scene.shot_tier == tier) for tier in (1, 2, 3)}
        st.caption(
            "Cinema Screenplay $0 routing · "
            f"Tier 1 hero {tier_counts[1]} (~30%) · Tier 2 atmosphere {tier_counts[2]} (~45%) · "
            f"Tier 3 inserts {tier_counts[3]} (~25%). Tier 1 uses local ComfyUI when configured, otherwise a manual Flow pack."
        )
        if st.button(
            "Rebalance $0 shot tiers",
            key=f"tf_{p.id}_rebalance_shot_tiers",
            disabled=running,
        ):
            tier_counts = filmmaking.assign_shot_tiers(plan, p.settings)
            p.set_plan(plan)
            p.save()
            _flash("Rebalanced local/manual shot tiers: " + ", ".join(
                f"Tier {tier} {count}" for tier, count in tier_counts.items()
            ))
            st.rerun()
    _alignment_beats_panel(p)
    _visual_bible_panel(p, running)
    _film_director_panel(p, running)
    _channel_library_panel(p, running)
    _style_reference_panel(p, running)
    _hero_clips_panel(p, running)
    bible = jobs.ensure_visual_bible(p)
    visual_gate = bool(bible.get("required") and not bible.get("approved"))
    if visual_gate:
        st.info("Approve the Visual Bible above before generating or rendering scene images.")
    engine_col, apply_col, choreo_col = st.columns([2, 1, 1])
    bulk_engine = engine_col.selectbox(
        "Bulk scene motion engine", list(VIDEO_SOURCES),
        format_func=lambda key: VIDEO_SOURCES[key], key=f"tf_{p.id}_storyboard_bulk_engine",
    )
    if apply_col.button("Apply to all", disabled=running, width="stretch"):
        for scene in plan.scenes:
            scene.video_source = bulk_engine
        p.set_plan(plan)
        p.save()
        _flash(f"Applied {VIDEO_SOURCES[bulk_engine]} to all scenes")
        st.rerun()
    if choreo_col.button("Auto-Choreograph", disabled=running or not plan.scenes, width="stretch",
                         help="Assigns non-repeating camera presets to adjacent scenes."):
        jobs.auto_choreograph(plan)
        p.set_plan(plan)
        p.save()
        _flash("Camera presets assigned without adjacent repeats")
        st.rerun()
    a1, a2, a3 = st.columns(3)
    if a1.button("🖼️ Generate all missing visuals + voices", width="stretch", disabled=running or visual_gate):
        jobs.MANAGER.start_render(p, assets_only=True)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    if a2.button("🎬 Render all scenes + final film", type="primary", width="stretch",
                 disabled=running or visual_gate):
        jobs.MANAGER.start_render(p)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    failed = [sc.id for sc in plan.scenes if p.state(sc.id).get("status") == "error"]
    if a3.button(f"🔁 Retry failed scenes ({len(failed)})", width="stretch",
                 disabled=running or not failed or visual_gate):
        jobs.MANAGER.start_render(p, failed, assemble=False)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    with st.expander("🧩 Conversational multi-clip editing", expanded=False):
        selected = st.multiselect(
            "Selected clips",
            [scene.id for scene in plan.scenes],
            format_func=lambda scene_id: next(
                (f"{scene.title} ({scene.id})" for scene in plan.scenes if scene.id == scene_id),
                scene_id,
            ),
            key=f"tf_{p.id}_multiclip_selection",
        )
        instruction = st.text_area(
            "Editing instruction",
            placeholder="Make these clips feel like the same rainy evening and improve transitions.",
            key=f"tf_{p.id}_multiclip_instruction",
        )
        if st.button("Generate edit plan", disabled=running, key=f"tf_{p.id}_multiclip_plan"):
            try:
                edit_plan = advanced_features.plan_multiclip_edit(selected, instruction)
                p.data.setdefault("multi_clip_edits", []).append(edit_plan)
                p.data["multi_clip_edits"] = p.data["multi_clip_edits"][-30:]
                p.save()
                st.success("Structured edit plan created. Originals remain untouched until approval.")
                st.json(edit_plan)
            except ValueError as exc:
                st.error(str(exc))
    chapter_groups = planner.group_chapters(plan.scenes)
    chapter_names = [name for name, _ in chapter_groups]
    chosen_chapter = st.selectbox("Storyboard chapter", chapter_names, key=f"tf_{p.id}_storyboard_chapter")
    chapter_scenes = next(items for name, items in chapter_groups if name == chosen_chapter)
    with st.expander(f"{chosen_chapter} · {len(chapter_scenes)} scenes", expanded=True):
        per = 10
        pages = max(1, (len(chapter_scenes) + per - 1) // per)
        page = st.radio(
            "Chapter scenes", list(range(pages)), horizontal=True,
            key=f"tf_{p.id}_storyboard_page_{chosen_chapter}",
            format_func=lambda value: f"{value * per + 1}–{min(len(chapter_scenes), (value + 1) * per)}",
        ) if pages > 1 else 0
        visible_scenes = chapter_scenes[page * per:(page + 1) * per]
        for i, _scene in visible_scenes:
            _scene_editor(p, plan, i, running)
        if st.button("➕ Add scene at end", disabled=running or n >= 250,
                     key=f"tf_{p.id}_add_scene_{chosen_chapter}"):
            last_scene = chapter_scenes[-1][1] if chapter_scenes else None
            added_scene = planner.Scene(
                title="New scene", image_prompt=last_scene.image_prompt if last_scene else "",
                chapter=chosen_chapter, duration=p.settings["scene_duration"],
            ).normalise(p.settings["style"], p.settings["scene_duration"])
            insert_at = chapter_scenes[-1][0] + 1 if chapter_scenes else len(plan.scenes)
            plan.scenes.insert(insert_at, added_scene)
            p.set_plan(plan)
            p.save()
            st.rerun()


def _autoclip_panel(p: jobs.Project, running: bool) -> None:
    outputs = p.data.get("outputs") or {}
    with st.expander("📱 AutoClip — standalone subject-aware Shorts", expanded=False):
        alignment_path = outputs.get("alignment")
        source = outputs.get("video")
        if not source or not Path(source).is_file() or not alignment_path or not Path(alignment_path).is_file():
            st.info("Render the film with word alignment first. AutoClip uses the saved word timestamps.")
            return
        try:
            words = json.loads(Path(alignment_path).read_text(encoding="utf-8"))
            candidates = alignment.score_viral_moments(words, float(outputs.get("duration") or 0), limit=5)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not score Shorts moments: {exc}")
            return
        if not candidates:
            st.warning("No eligible word-timed windows were found. Longer narration (at least about 30 seconds) is needed.")
            return
        labels = {
            f"{item['score']}/100 · {_fmt_time(item['start'])}–{_fmt_time(item['end'])} · {item['title']}": index
            for index, item in enumerate(candidates)
        }
        selected = st.multiselect("Choose 1–5 standalone moments", list(labels),
                                  default=list(labels)[:min(2, len(labels))], key=f"tf_{p.id}_autoclip_choice")
        st.caption("The heuristic virality score is a ranking aid, not a prediction of audience performance. Face detection "
                   "tracks the largest face; visual saliency is used when no face is found.")
        presets = ["Hormozi Bounce", "Clean Documentary", "Karaoke Glow", "Minimalist White", "Shorts Pop"]
        current_preset = p.settings.get("caption_preset", presets[0])
        preset = st.selectbox("Shorts caption preset", presets,
                              index=presets.index(current_preset) if current_preset in presets else 0,
                              key=f"tf_{p.id}_autoclip_caption")
        if p.settings.get("caption_preset") != preset:
            p.settings["caption_preset"] = preset
            p.save()
        if st.button("Render selected Shorts to project/shorts", disabled=running or not selected,
                     key=f"tf_{p.id}_autoclip_render"):
            directory = p.dir / "shorts"
            directory.mkdir(parents=True, exist_ok=True)
            saved = []
            try:
                accent = p.settings.get("brand_accent_color", "#22D3EE")
                for selection in selected:
                    item = candidates[labels[selection]]
                    filename = re.sub(r"[^a-z0-9]+", "-", item["title"].lower()).strip("-")[:48] or "short"
                    target = directory / f"{filename}_{int(item['start']):04d}.mp4"
                    render.make_autoclip_short(Path(source), target, float(item["start"]), float(item["end"]),
                                               words=words, accent=accent, caption_preset=preset)
                    saved.append(str(target))
                outputs["autoclips"] = list(dict.fromkeys((outputs.get("autoclips") or []) + saved))
                p.data["outputs"] = outputs
                p.data["autoclip_candidates"] = candidates
                p.save()
                _flash(f"Rendered {len(saved)} subject-reframed Short(s)")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"AutoClip render failed: {exc}")
        for path in outputs.get("autoclips") or []:
            if Path(path).is_file():
                st.video(path)
                with open(path, "rb") as short_file:
                    st.download_button("Download Short", short_file, file_name=Path(path).name,
                                       mime="video/mp4", key=f"tf_{p.id}_autoclip_dl_{Path(path).name}")


def _export_presets_panel(p: jobs.Project, running: bool) -> None:
    st.fragment(_export_presets_panel_body, run_every=2.0 if running else None)(p, running)


def _export_presets_panel_body(p: jobs.Project, running: bool) -> None:
    presets = export_presets.load_presets()
    outputs = p.data.get("outputs") or {}
    source = Path(outputs.get("video") or "")
    with st.expander("📦 Export Presets", expanded=False):
        labels = {f"{preset.platform} · {preset.aspect_ratio} · {preset.width}×{preset.height}":
                  preset_id for preset_id, preset in presets.items()}
        selected_labels = st.multiselect(
            "Prepare platform-ready files", list(labels),
            key=f"tf_{p.id}_export_presets",
        )
        selected = [labels[label] for label in selected_labels]
        fit_label = st.selectbox(
            "16:9 to 9:16 framing", ["Center crop", "Blurred-background letterbox"],
            key=f"tf_{p.id}_export_fit",
        )
        fit = "crop" if fit_label == "Center crop" else "blur"
        st.caption("Local FFmpeg exports only; nothing is posted. Platform limits are advisory and were last reviewed "
                   "on the date shown in each preset.")
        if source.is_file() and selected:
            for preset_id in selected:
                preset = presets[preset_id]
                try:
                    alignment_path = Path(outputs.get("alignment") or "")
                    caption_boxes = export_presets.caption_bounds(preset) if alignment_path.is_file() else []
                    warnings = export_presets.validate_export(
                        source, preset, caption_boxes, (preset.width, preset.height),
                    )
                    if warnings:
                        st.warning(f"{preset.platform} pre-export: " + " ".join(warnings))
                    else:
                        st.success(f"{preset.platform} pre-export checks found no warnings.")
                except (OSError, RuntimeError, ValueError) as exc:
                    st.warning(f"{preset.platform} pre-export checks unavailable: {exc}")
        elif not source.is_file():
            st.info("Render the project video before preparing platform exports.")
        queue = p.data.get("exports") or {}
        visible_ids = list(dict.fromkeys(selected + [pid for pid, row in queue.items()
                                                     if isinstance(row, dict) and row.get("status") in
                                                     ("running", "done", "error", "cancelled")]))
        for preset_id in visible_ids:
            preset = presets.get(preset_id)
            if not preset:
                continue
            row = queue.get(preset_id) or {}
            status = row.get("status", "not exported")
            st.markdown(f"**{preset.platform}** · {status} · limits reviewed {preset.last_reviewed.isoformat()}")
            if row.get("status") == "running":
                st.progress(float(row.get("progress") or 0.0), text=f"Exporting {preset.platform}")
            if row.get("error"):
                st.warning(row["error"])
            for warning in row.get("warnings") or []:
                st.warning(warning)
            if row.get("video") and Path(row["video"]).is_file():
                with open(row["video"], "rb") as export_file:
                    st.download_button(
                        f"Download {preset.platform} video", export_file,
                        file_name=Path(row["video"]).name, mime="video/mp4",
                        key=f"tf_{p.id}_export_video_{preset_id}",
                    )
                metadata_file = Path(row["video"]).parent / "metadata.json"
                if metadata_file.is_file():
                    with open(metadata_file, "rb") as export_metadata:
                        st.download_button(
                            f"Download {preset.platform} metadata", export_metadata,
                            file_name=f"{preset_id}_metadata.json", mime="application/json",
                            key=f"tf_{p.id}_export_metadata_{preset_id}",
                        )
                reminder = (row.get("metadata") or {}).get("manual_disclosure_reminder")
                if reminder:
                    st.info(reminder)
        if st.button("Export selected presets", disabled=running or not selected or not source.is_file(),
                     type="primary", key=f"tf_{p.id}_export_start"):
            if jobs.MANAGER.start_export_presets(p, selected, fit):
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()


def _interactive_timeline(p: jobs.Project, plan: planner.CinematicPlan) -> None:
    scenes = plan.scenes
    component_key = f"tf_{p.id}_scrubber_{p.data.get('rev', 0)}"
    previous = st.session_state.get(component_key)
    if not isinstance(previous, dict):
        previous = {}
    durations = previous.get("durations")
    if not isinstance(durations, list) or len(durations) != len(scenes):
        durations = [float(scene.duration) for scene in scenes]

    outputs = p.data.get("outputs") or {}
    waveform_path = Path(outputs.get("narration_stem") or p.dir / "final" / "narration_stem.wav")
    waveform = []
    if waveform_path.is_file():
        try:
            waveform = audio.waveform_envelope(
                waveform_path, p.dir / "work" / "timeline_waveform.json", buckets=900
            )
        except (OSError, ValueError, audio.wave.Error) as exc:
            st.warning(f"Could not read the narration waveform: {exc}")

    beats = p.data.get("beat_times") or []
    beat_cache = p.dir / "work" / "beats.json"
    if not beats and beat_cache.is_file():
        try:
            cached_beats = json.loads(beat_cache.read_text(encoding="utf-8"))
            beats = cached_beats.get("beats", []) if isinstance(cached_beats, dict) else []
        except (OSError, ValueError):
            beats = []
    timeline_scenes = [{
        "id": scene.id,
        "title": scene.title or f"Scene {index + 1}",
        "chapter": scene.chapter,
        "duration": float(durations[index]),
        "status": p.state(scene.id).get("status", "pending"),
    } for index, scene in enumerate(scenes)]
    value = _timeline_scrubber(
        scenes=timeline_scenes,
        waveform=waveform,
        beats=beats,
        initial_selected=int(previous.get("selected", 0)),
        initial_durations=durations,
        key=component_key,
        default=None,
    )
    if isinstance(value, dict):
        st.session_state[component_key] = value
        selected = max(0, min(len(scenes) - 1, int(value.get("selected", 0)))) if scenes else 0
        if scenes:
            st.caption(f"Selected scene {selected + 1}: {scenes[selected].title}")
        candidate = value.get("durations")
        if isinstance(candidate, list) and len(candidate) == len(scenes) and any(
                abs(float(candidate[index]) - float(scenes[index].duration)) > 0.05
                for index in range(len(scenes))):
            if st.button("Apply scrubber duration edits", disabled=_running(p),
                         key=f"{component_key}_apply"):
                for scene, duration in zip(scenes, candidate):
                    scene.duration = round(max(2.0, min(30.0, float(duration))), 1)
                p.set_plan(plan)
                p.save()
                st.rerun()

    qa_key = f"{p.id}_retention_qa"
    if st.button("📈 Run retention & pacing telemetry", disabled=_running(p), key=f"{qa_key}_run"):
        words = []
        alignment_file = p.dir / "alignment.json"
        if alignment_file.is_file():
            try:
                cached_words = json.loads(alignment_file.read_text(encoding="utf-8"))
                words = cached_words if isinstance(cached_words, list) else []
            except (OSError, ValueError) as exc:
                st.error(f"Could not read word alignment for telemetry: {exc}")
        result = timeline_qa.analyze(
            scenes, words, p.data.get("scene_state") or {}, int(p.settings.get("fps", 30))
        )
        alignment_file = p.dir / "alignment.json"
        clip_sigs = [
            jobs._file_sig(str(p.state(scene.id).get("clip", "")))
            for scene in scenes
        ]
        result["fingerprint"] = jobs._fp(
            [(scene.id, scene.duration, scene.narration) for scene in scenes],
            jobs._file_sig(str(alignment_file)) if alignment_file.is_file() else "",
            clip_sigs,
        )
        p.data["retention_qa"] = result
        p.save()
    qa = p.data.get("retention_qa")
    alignment_file = p.dir / "alignment.json"
    clip_sigs = [jobs._file_sig(str(p.state(scene.id).get("clip", ""))) for scene in scenes]
    current_qa_fingerprint = jobs._fp(
        [(scene.id, scene.duration, scene.narration) for scene in scenes],
        jobs._file_sig(str(alignment_file)) if alignment_file.is_file() else "",
        clip_sigs,
    )
    if isinstance(qa, dict) and qa.get("fingerprint") == current_qa_fingerprint:
        with st.expander("Retention and pacing telemetry", expanded=bool(qa.get("findings"))):
            if qa.get("timeline"):
                st.line_chart(qa["timeline"], x="time", y="risk", x_label="Timeline (seconds)",
                              y_label="Retention risk")
            findings = sorted(qa.get("findings", []), key=lambda item: item.get("severity", 0), reverse=True)
            if findings:
                st.dataframe([{"Type": item["kind"].replace("_", " ").title(),
                               "Time": f"{item['start']:.1f}–{item['end']:.1f}s",
                               "Finding": item["message"],
                               "Suggested next step": item["recommendation"]} for item in findings[:30]],
                             hide_index=True, width="stretch")
            else:
                st.success("No long silence, slow narration, fast captions, hook-density, or low-motion flags found.")
            if not (p.dir / "alignment.json").is_file():
                st.caption("Run voice alignment to include silence and caption-speed analysis.")
    elif isinstance(qa, dict):
        st.caption("Timeline or render inputs changed; rerun telemetry for current results.")


def page_timeline() -> None:
    p = _project()
    plan = p.plan if p else None
    if not plan:
        st.info("Generate a plan in **✨ Create** first.")
        return
    running = _running(p)
    st.markdown("#### 🎞️ Timeline & Visual Pacing")
    _alignment_beats_panel(p)
    with st.expander("🎼 Scene-aware soundtrack arrangement", expanded=False):
        identity = p.data.get("original_music")
        if identity:
            arrangement = identity.get("arrangement") or ai_music_director.create_scene_arrangement(p, identity)
            rows = [{
                "Scene": section["scene_id"],
                "Title": section["title"],
                "Section": section["section"],
                "Start": section["start"],
                "Duration": section["duration"],
                "Intensity": section["intensity"],
                "Fade in": section["fade_in"],
                "Fade out": section["fade_out"],
                "Duck": section["duck_to_narration"],
                "Override": section["override"],
            } for section in arrangement["sections"]]
            if rows:
                import pandas as pd
                edited = st.data_editor(
                    pd.DataFrame(rows),
                    hide_index=True,
                    width="stretch",
                    key=f"tf_{p.id}_scene_music_arrangement",
                    disabled=running,
                )
                if st.button("Approve scene music arrangement", key=f"tf_{p.id}_approve_music_arrangement"):
                    identity["arrangement"] = dict(arrangement)
                    identity["arrangement"]["approved"] = True
                    identity["arrangement"]["sections"] = [
                        {**section, "intensity": float(row["Intensity"]),
                         "fade_in": float(row["Fade in"]), "fade_out": float(row["Fade out"]),
                         "override": str(row["Override"]), "duck_to_narration": bool(row["Duck"]),
                         "section": str(row["Section"])}
                        for section, (_, row) in zip(arrangement["sections"], edited.iterrows())
                    ]
                    p.data["original_music"] = identity
                    p.save()
                    st.success("Scene-aware soundtrack arrangement approved.")
            st.caption("Narration alignment and beat markers drive fade timing and ducking where available.")
        else:
            st.info("Create and approve an Original Music identity in Audio first.")

    est_total = _est_runtime(p, plan)
    try:
        tgt_total = float(p.settings.get("target_duration") or 0)
    except (ValueError, TypeError):
        tgt_total = 0.0
    if tgt_total <= 0:
        tgt_total = float(len(plan.scenes) * p.settings.get("scene_duration", 6.0))
    all_words = sum(len(sc.narration.split()) for sc in plan.scenes)

    # Top KPI Bar
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Target Runtime", _fmt_time(tgt_total))
    k2.metric("Est. Runtime", _fmt_time(est_total), delta=f"{est_total - tgt_total:+.0f}s" if abs(est_total - tgt_total) >= 1.0 else "on target")
    k3.metric("Scenes Count", f"{len(plan.scenes)} cuts")
    k4.metric("Total Spoken Words", f"{all_words} words", help="Based on standard ~2.35 words/sec narration speed")
    if st.button("🧪 Run free local visual QA", disabled=running):
        scene_states = p.data.get("scene_state") or {}
        qa_inputs = []
        for scene in plan.scenes:
            state = scene_states.get(scene.id) or {}
            image = state.get("locked_image") or state.get("image", "")
            clip = next(
                (path for path in (state.get("clip"), scene.hero_clip) if path and Path(path).is_file()),
                "",
            )
            qa_inputs.append((scene.id, jobs._file_sig(str(image)), jobs._file_sig(str(clip))))
        reference_inputs = sorted(
            (str(name), jobs._file_sig(str(path)))
            for name, path in (p.settings.get("char_refs") or {}).items()
        )
        fingerprint = jobs._fp(qa_inputs, reference_inputs, jobs.render_size(p.settings)[:2])
        previous_qa = p.data.get("visual_qa") or {}
        if previous_qa.get("fingerprint") == fingerprint:
            st.info("Visual QA is unchanged; showing the cached report.")
        else:
            qa = jobs.quality.inspect_project(
                plan, scene_states, p.settings.get("char_refs") or {},
                jobs.render_size(p.settings)[:2], include_video=True,
            )
            qa["fingerprint"] = fingerprint
            p.data["visual_qa"] = qa
            p.save()
    _visual_qa_panel(p)
    with st.expander("🛠️ Advanced post-production tools", expanded=False):
        tool1, tool2 = st.columns(2)
        with tool1:
            st.markdown("**Object edit / mask version**")
            operation = st.selectbox(
                "Operation", ["remove", "replace", "insert", "appearance", "colour", "background"],
                key=f"tf_{p.id}_advanced_object_operation",
            )
            edit_prompt = st.text_area(
                "Natural-language edit",
                key=f"tf_{p.id}_advanced_object_prompt",
                placeholder="Remove the passing pedestrian while preserving the main character.",
            )
            mask_upload = st.file_uploader(
                "Optional object/mask image", type=["png", "jpg", "jpeg", "webp"],
                key=f"tf_{p.id}_advanced_object_mask",
            )
            if st.button("Create preserved edit version", disabled=running,
                         key=f"tf_{p.id}_advanced_object_create"):
                clip = next(
                    (scene.hero_clip for scene in plan.scenes if scene.hero_clip and Path(scene.hero_clip).is_file()),
                    "",
                )
                if not clip:
                    st.warning("No approved scene clip is available for object editing.")
                else:
                    record = advanced_features.create_edit_version(
                        p, plan.scenes[0].id, Path(clip), operation, edit_prompt,
                    )
                    base_url = str(p.settings.get("comfyui_url", "")).strip()
                    workflow_path = str(p.settings.get("comfyui_video_edit_workflow_json", "")).strip()
                    preset = str(p.settings.get("comfyui_video_edit_preset", "video_object_edit"))
                    mask_path = None
                    if mask_upload is not None:
                        mask_path = Path(_save_upload(
                            p, mask_upload, "advanced_edits", f"{record['id']}_mask",
                        ))
                    if base_url and workflow_path and Path(workflow_path).is_file():
                        try:
                            output = p.dir / "advanced_edits" / plan.scenes[0].id / f"{record['id']}.mp4"
                            generated = comfyui_bridge.generate_video_edit(
                                base_url, preset, Path(workflow_path), Path(clip),
                                f"{operation}: {edit_prompt}".strip(),
                                output, mask_image=mask_path,
                                should_cancel=lambda: bool(running),
                                allow_remote=bool(p.settings.get("allow_remote_comfy", False)),
                            )
                            record["path"] = str(generated)
                            record["status"] = "generated"
                            p.save()
                            st.success(f"Edit version {record['id']} generated; original clip is unchanged.")
                            st.video(str(generated))
                        except (RuntimeError, ValueError, TimeoutError, OSError) as exc:
                            record["status"] = "workflow_error"
                            record["error"] = str(exc)
                            p.save()
                            st.error(f"ComfyUI edit unavailable: {exc}")
                            st.caption("The FFmpeg outpaint/other local fallbacks remain available.")
                    else:
                        st.success(f"Edit version {record['id']} planned; original clip is unchanged.")
                        st.caption("Configure a compatible exported ComfyUI video-edit workflow to generate it.")
        with tool2:
            st.markdown("**Motion path / outpaint**")
            motion_preset = st.selectbox(
                "Motion preset", list(advanced_features.MOTION_PATH_PRESETS),
                key=f"tf_{p.id}_advanced_motion",
            )
            motion_name = st.text_input(
                "Template name", key=f"tf_{p.id}_advanced_motion_name",
            )
            if st.button("Save motion template", key=f"tf_{p.id}_advanced_motion_save"):
                try:
                    template = advanced_features.save_motion_template(
                        p, motion_name, [{"x": 0.2, "y": 0.5}, {"x": 0.8, "y": 0.5}],
                        motion_preset,
                    )
                    st.success(f"Saved motion template {template['name']}.")
                except ValueError as exc:
                    st.error(str(exc))
            target_ratio = st.selectbox(
                "Outpainting target", list(advanced_features.OUTPAINT_TARGETS),
                key=f"tf_{p.id}_advanced_outpaint",
            )
            subject_x = st.slider(
                "Subject horizontal position", 0.0, 1.0, 0.5, 0.05,
                key=f"tf_{p.id}_advanced_subject_x",
            )
            if st.button("Create FFmpeg outpaint fallback", disabled=running,
                         key=f"tf_{p.id}_advanced_outpaint_run"):
                clip = next(
                    (state.get("clip") for state in p.data.get("scene_state", {}).values()
                     if state.get("clip") and Path(state["clip"]).is_file()),
                    "",
                )
                if not clip:
                    st.warning("No generated clip is available.")
                else:
                    source = Path(clip)
                    output = p.dir / "advanced_outpaint" / f"{source.stem}-{target_ratio.replace(' ', '_').replace(':', 'x')}.mp4"
                    try:
                        report = advanced_features.outpaint_fallback(
                            source, output, target_ratio, subject_x,
                        )
                        st.success("Outpaint fallback created without stretching the source.")
                        st.json(report)
                    except (RuntimeError, ValueError, FileNotFoundError) as exc:
                        st.error(str(exc))
    engine_col, apply_col, choreo_col = st.columns([2, 1, 1])
    bulk_engine = engine_col.selectbox(
        "Bulk videoSource", list(VIDEO_SOURCES),
        format_func=lambda key: VIDEO_SOURCES[key], key=f"tf_{p.id}_timeline_bulk_engine",
    )
    if apply_col.button("Apply engine", disabled=running, width="stretch"):
        for scene in plan.scenes:
            scene.video_source = bulk_engine
        p.set_plan(plan)
        p.save()
        _flash(f"Applied {VIDEO_SOURCES[bulk_engine]} to all scenes")
        st.rerun()
    if choreo_col.button("Auto-Choreograph", disabled=running or not plan.scenes, width="stretch"):
        jobs.auto_choreograph(plan)
        p.set_plan(plan)
        p.save()
        _flash("Camera presets assigned without adjacent repeats")
        st.rerun()

    chapter_groups = planner.group_chapters(plan.scenes)
    chapter_names = [name for name, _ in chapter_groups]
    chosen_chapter = st.selectbox("Timeline chapter", chapter_names, key=f"tf_{p.id}_timeline_chapter")
    chapter_items = next(items for name, items in chapter_groups if name == chosen_chapter)

    all_scenes_dur = max(1.0, sum(sc.duration for sc in plan.scenes))
    timeline_per_page = 10
    timeline_pages = max(1, (len(chapter_items) + timeline_per_page - 1) // timeline_per_page)
    timeline_page = st.radio(
        "Chapter timeline scenes", list(range(timeline_pages)), horizontal=True,
        key=f"tf_{p.id}_timeline_page_{chosen_chapter}",
        format_func=lambda value: f"{value * timeline_per_page + 1}–"
                                  f"{min(len(chapter_items), (value + 1) * timeline_per_page)}",
    ) if timeline_pages > 1 else 0
    visible_chapter_items = chapter_items[
        timeline_page * timeline_per_page:(timeline_page + 1) * timeline_per_page
    ]
    _interactive_timeline(p, plan)
    with st.expander(f"{chosen_chapter} · {len(chapter_items)} scenes", expanded=True):
        st.caption("Use the scrubber above to select a scene or drag a cut edge. Apply duration changes in the timeline editor below.")

    # Scale button if there is a duration difference
    t_btn1, t_btn2 = st.columns([2, 1])
    if t_btn1.button(f"🎯 Auto-Scale All Scenes to Match Target Duration ({_fmt_time(tgt_total)})", disabled=running or not plan.scenes):
        if all_scenes_dur > 0:
            jobs.auto_scale_scene_durations(plan, tgt_total)
            p.set_plan(plan)
            p.save()
            _flash(f"All {len(plan.scenes)} scenes scaled to match {_fmt_time(tgt_total)}")
            st.rerun()

    thumbs = st.columns(min(10, max(1, len(visible_chapter_items))))
    for local_index, (i, sc) in enumerate(visible_chapter_items):
        img = _scene_thumb(p, sc)
        with thumbs[local_index]:
            if img:
                st.image(img, width="stretch")
            st.caption(f"{i + 1}. {sc.title[:16]}")

    import pandas as pd
    rows = []
    for i, sc in visible_chapter_items:
        video_source = sc.video_source if sc.video_source in VIDEO_SOURCES else "original_motion"
        motion_preset = sc.motion_preset if sc.motion_preset in jobs.MOTION_PRESETS else "dolly_in"
        rows.append({"#": i + 1, "Title": sc.title, "Source": sc.source, "Video engine": video_source,
                     "Motion preset": motion_preset, "Min sec": sc.duration,
                     "Camera": sc.camera_move, "Shot": sc.shot_type, "Transition": sc.transition,
                     "J-cut (s)": sc.audio_lead_in_sec, "L-cut (s)": sc.audio_trail_out_sec,
                     "Atmosphere": sc.atmosphere, "Music cue": sc.music_cue or "", "SFX": sc.sfx, "Ambience": sc.ambience,
                     "Status": p.state(sc.id).get("status", "pending")})
    df = pd.DataFrame(rows)
    cfg = {
        "#": st.column_config.NumberColumn(disabled=True, width="small"),
        "Source": st.column_config.SelectboxColumn(options=list(SOURCES)),
        "Video engine": st.column_config.SelectboxColumn(options=list(VIDEO_SOURCES)),
        "Motion preset": st.column_config.SelectboxColumn(options=list(jobs.MOTION_PRESETS)),
        "Min sec": st.column_config.NumberColumn(min_value=2.0, max_value=30.0, step=0.5),
        "Camera": st.column_config.SelectboxColumn(options=list(cinema.CAMERA_MOVES)),
        "Shot": st.column_config.SelectboxColumn(options=cinema.SHOT_TYPES),
        "Transition": st.column_config.SelectboxColumn(options=list(cinema.TRANSITIONS)),
        "J-cut (s)": st.column_config.NumberColumn(min_value=0.0, max_value=2.0, step=0.05),
        "L-cut (s)": st.column_config.NumberColumn(min_value=0.0, max_value=3.0, step=0.05),
        "Atmosphere": st.column_config.SelectboxColumn(options=list(cinema.ATMOSPHERES)),
        "Music cue": st.column_config.SelectboxColumn(options=["", "calm", "build", "tension", "climax", "resolve", "silence"]),
        "SFX": st.column_config.SelectboxColumn(options=cinema.SFX),
        "Ambience": st.column_config.SelectboxColumn(options=cinema.AMBIENCES),
        "Status": st.column_config.TextColumn(disabled=True),
    }
    edited = st.data_editor(df, column_config=cfg, hide_index=True, width="stretch",
                            key=f"tf_{p.id}_tl_{p.data.get('rev', 0)}", disabled=running)
    if st.button("💾 Apply timeline edits", type="primary", disabled=running):
        for _, row in edited.iterrows():
            sc = plan.scenes[int(row["#"]) - 1]
            sc.title, sc.source, sc.duration = str(row["Title"]), str(row["Source"]), float(row["Min sec"])
            sc.video_source, sc.motion_preset = str(row["Video engine"]), str(row["Motion preset"])
            sc.camera_move, sc.shot_type, sc.transition = row["Camera"], row["Shot"], row["Transition"]
            sc.audio_lead_in_sec = float(row["J-cut (s)"])
            sc.audio_trail_out_sec = float(row["L-cut (s)"])
            sc.atmosphere, sc.music_cue, sc.sfx, sc.ambience = row["Atmosphere"], row["Music cue"] or "", row["SFX"], row["Ambience"]
        p.set_plan(plan)
        p.save()
        _flash("Timeline updated")
        st.rerun()

    st.markdown("#### 📺 Channel Branding & Watermark")
    b1, b2, b3 = st.columns(3)
    with b1:
        setting(p, "channel_name", "text", "Channel Name", placeholder="e.g. theMedNurses")
    with b2:
        setting(p, "brand_position", "select", "Watermark Position", options=BRAND_POSITIONS)
    with b3:
        setting(p, "brand_overlay", "toggle", "Burn Watermark on Video")
    if p.settings.get("channel_name") or p.settings.get("channel_logo_path"):
        _display_brand_badge(p.settings.get("channel_name", ""), p.settings.get("channel_logo_path"))

    st.markdown("#### 🎨 Cinematic look (whole film)")
    look1, look2 = st.columns(2)
    with look1:
        setting(
            p, "color_match_strength", "slider", "Cross-shot CIE Lab color match",
            min_value=0.0, max_value=1.0, step=0.05,
            help="Reinhard-matches each source to the Visual Bible master reference (0.45 is a subtle default).",
        )
    with look2:
        setting(
            p, "film_emulation", "toggle", "Enable film emulation",
            help="Luminance-weighted grain and warm red-orange highlight halation.",
        )
    c1, c2, c3 = st.columns(3)
    with c1:
        setting(p, "grade", "select", "Colour grade", options=[""] + list(cinema.GRADES),
                format_func=lambda g: g or f"Style default ({cinema.STYLES.get(p.settings['style'], {}).get('grade')})")
        setting(p, "atmosphere", "select", "Atmosphere", options=["auto"] + list(cinema.ATMOSPHERES),
                format_func=lambda a: "Per scene (AI)" if a == "auto" else cinema.ATMOSPHERES[a])
        setting(p, "atmosphere_intensity", "slider", "Atmosphere intensity", min_value=0.0, max_value=2.0, step=0.1)
        setting(p, "camera_intensity", "slider", "Camera motion intensity", min_value=0.3, max_value=2.0, step=0.1)
    with c2:
        setting(p, "grain", "slider", "Film grain", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "bloom", "slider", "Bloom / glow", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "vignette", "slider", "Vignette", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "dof", "slider", "Depth of field (edge blur)", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "halation", "slider", "Film halation (warm highlight glow)", min_value=0.0, max_value=1.0, step=0.05,
                help="The red-orange glow film stock shows around bright lights. 0.2–0.35 looks like 35 mm.")
    with c3:
        setting(p, "chroma", "slider", "Chromatic aberration", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "sharpen", "slider", "Sharpen", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "letterbox", "toggle", "Cinematic letterbox (2.39:1 bars)")
        setting(p, "title_card", "toggle", "Opening title card")
        setting(p, "gate_weave", "toggle", "Film gate weave", help="Tiny organic frame drift like a film projector.")
        setting(p, "resample", "select", "Camera resampling", options=["bilinear", "bicubic"],
                help="Bicubic is slightly sharper on strong zooms but ~2.5× slower to render.")
    st.markdown("#### 💬 Subtitles & transitions")
    d1, d2, d3 = st.columns(3)
    with d1:
        setting(p, "subtitle_style", "select", "Burned-in subtitles", options=list(cinema.SUBTITLE_STYLES),
                help=" · ".join(f"{k}: {v}" for k, v in cinema.SUBTITLE_STYLES.items()))
    with d2:
        setting(p, "caption_words", "slider", "Words per caption", min_value=3, max_value=12, step=1)
    with d3:
        setting(p, "transition_override", "select", "Transitions", options=[""] + list(cinema.TRANSITIONS),
                format_func=lambda t: t or "Per scene (AI)")
    setting(p, "kinetic_captions", "toggle", "Burn in kinetic word-highlight captions",
            help="Uses word-level transcription, 2–4 word context lines, and the channel accent color.")
    if p.settings.get("kinetic_captions", False):
        setting(p, "caption_preset", "select", "Viral caption preset",
                options=["Hormozi Bounce", "Clean Documentary", "Karaoke Glow",
                         "Minimalist White", "Shorts Pop"])
        color = st.color_picker("Kinetic caption highlight color", p.settings.get("caption_color", "#22D3EE"),
                                key=f"tf_{p.id}_caption_color")
        if color != p.settings.get("caption_color"):
            p.settings["caption_color"] = color
            p.save()
    st.markdown("#### 🎛️ LUT & pacing")
    channel_luts = jobs.load_channel_library(str(p.settings.get("channel_name", ""))).get("luts", [])
    bundled_lut_dir = Path(__file__).resolve().parents[1] / "assets" / "luts"
    lut_options = {"None": ""}
    if bundled_lut_dir.is_dir():
        lut_options.update({
            f"TubeForge · {path.stem.replace('_', ' ')}": str(path)
            for path in sorted(bundled_lut_dir.glob("*.cube"))
        })
    lut_options.update({
        f"Channel · {item.get('name', 'Custom LUT')} [{Path(item['path']).stem[-6:]}]": item["path"]
        for item in channel_luts
    })
    current_lut = str(p.settings.get("lut_path", ""))
    selected_lut = st.selectbox(
        "3D colour LUT", list(lut_options),
        index=next((index for index, value in enumerate(lut_options.values()) if value == current_lut), 0),
        key=f"tf_{p.id}_lut_choice",
        disabled=running,
    )
    if lut_options[selected_lut] != current_lut:
        p.settings["lut_path"] = lut_options[selected_lut]
        p.save()
    if p.settings.get("lut_path"):
        setting(p, "lut_strength", "slider", "LUT intensity", min_value=0.0, max_value=1.0, step=0.05)
    setting(p, "beat_sync_cuts", "toggle", "Snap visual cuts to music beats (±0.35s)")


def page_audio() -> None:
    p = _project()
    if not p:
        st.info("Create a project first.")
        return
    running = _running(p)
    s = p.settings
    with st.expander("🎧 Synchronized audio & stems", expanded=False):
        clip_candidates = [
            path for state in p.data.get("scene_state", {}).values()
            for path in (state.get("clip"), state.get("hero_clip"))
            if path and Path(path).is_file()
        ]
        selected_clip = st.selectbox(
            "Preview clip", [""] + clip_candidates,
            key=f"tf_{p.id}_sync_clip",
        )
        if selected_clip:
            report = advanced_features.synchronized_audio_report(Path(selected_clip))
            st.json(report)
            st.caption("TubeForge keeps generated audio separate and provides ducking/mixing at render.")
    st.markdown("#### 🎙️ Narrator")
    c1, c2 = st.columns(2)
    with c1:
        setting(p, "language", "select", "Language", options=list(tts.EDGE_VOICES))
        if s["language"] == "English":
            engine_options = ["kokoro", "groq_orpheus", "sarvam", "edge"]
        elif s["language"] == "Hindi":
            engine_options = ["sarvam", "edge"]
        else:
            engine_options = ["edge"]
        engine_options += ["chatterbox", "qwen3_tts", "dia"]
        engine_key = f"tf_{p.id}_voice_engine"
        engine = s.get("voice_engine", "kokoro")
        if engine not in engine_options:
            engine = engine_options[0]
            st.session_state[engine_key] = engine
        eng = st.selectbox(
            "Production voice engine",
            engine_options,
            index=engine_options.index(engine),
            format_func=lambda key: tts.TTS_ENGINES[key],
            key=engine_key,
            disabled=running,
        )
        if eng != s.get("voice_engine"):
            p.settings["voice_engine"] = eng
            p.save()
        st.caption("Kokoro runs offline and is the default English production voice. Edge is labeled as a fast draft preview.")
        opts = tts.voice_options(s["language"], eng)
        labels = dict(opts)
        if opts:
            voice_ids = [v for v, _ in opts]
            voice = s.get("voice") if s.get("voice") in voice_ids else voice_ids[0]
            selected_voice = st.selectbox(
                "Voice",
                voice_ids,
                index=voice_ids.index(voice),
                format_func=lambda v: labels.get(v, v),
                key=f"tf_{p.id}_voice_{eng}",
                disabled=running,
            )
            if selected_voice != s.get("voice"):
                p.settings["voice"] = selected_voice
                p.save()
        else:
            st.warning("No production voices are available for this language. Select Edge TTS (Fast Draft Preview).")
        if eng in ("chatterbox", "qwen3_tts", "dia"):
            service_name = {"chatterbox": "CHATTERBOX_URL", "qwen3_tts": "QWEN3_TTS_URL",
                            "dia": "DIA_TTS_URL"}[eng]
            st.caption("This adapter sends text only to an explicitly configured loopback service; it never contacts a hosted endpoint.")
            if not config.secret(service_name):
                st.warning(f"{service_name} is not configured in the server environment.")
        if eng == "chatterbox":
            consent = setting(
                p, "local_voice_clone_consent", "toggle",
                "I own or have explicit permission to use this reference voice",
            )
            reference = p.settings.get("local_voice_reference_path", "")
            if reference and Path(reference).is_file():
                st.caption(f"Local reference voice: {Path(reference).name}")
            reference_upload = st.file_uploader(
                "Chatterbox reference WAV (25 MiB maximum)", type=["wav"],
                key=f"tf_{p.id}_chatterbox_reference",
                disabled=running or not consent,
            )
            if reference_upload is not None and st.button(
                "Save local voice reference", disabled=running or not consent,
                key=f"tf_{p.id}_save_chatterbox_reference",
            ):
                if len(reference_upload.getvalue()) > 25 * 1024 * 1024:
                    st.error("Chatterbox reference WAV must be 25 MiB or smaller.")
                else:
                    p.settings["local_voice_reference_path"] = _save_upload(
                        p, reference_upload, "audio", "local_voice_reference",
                    )
                    p.save()
                    st.success("Voice reference saved in this project's local audio folder.")
    with c2:
        setting(p, "voice_speed", "slider", "Speed", min_value=0.7, max_value=1.4, step=0.05)
        if eng == "edge":
            setting(p, "voice_pitch", "slider", "Pitch (Hz)", min_value=-30, max_value=30, step=1)
        setting(p, "dialogue_voices", "toggle", "Distinct voices for character dialogue")
        if st.button("▶ Preview narrator", disabled=running):
            with st.spinner("Synthesising…"):
                try:
                    st.session_state["tf_prev_narrator"] = tts.sample(
                        s.get("voice", "af_bella"), s["language"], eng, s["voice_speed"]
                    )
                except Exception as e:  # noqa: BLE001
                    st.session_state.pop("tf_prev_narrator", None)
                    st.error(f"Voice preview failed: {e}")
        if st.session_state.get("tf_prev_narrator"):
            st.audio(st.session_state["tf_prev_narrator"], format="audio/mp3")
        if st.button("▶ Fast draft preview (Edge TTS)", disabled=running):
            try:
                draft_voice = tts.voice_options(s["language"], "edge")[0][0]
                st.session_state["tf_prev_draft"] = tts.sample(
                    draft_voice, s["language"], "edge", s["voice_speed"]
                )
            except Exception as e:  # noqa: BLE001
                st.session_state.pop("tf_prev_draft", None)
                st.error(f"Draft preview failed: {e}")
        if st.session_state.get("tf_prev_draft"):
            st.audio(st.session_state["tf_prev_draft"], format="audio/mp3")
        if eng == "sarvam":
            st.caption("Sarvam uses the SARVAM_API_KEY server environment variable and supports Hindi/Indian English code-switching.")
            if not config.sarvam_key():
                st.warning("SARVAM_API_KEY is not configured in the server environment.")
        if eng == "groq_orpheus" and not config.groq_key():
            st.warning("GROQ_API_KEY is not configured; Groq Orpheus cannot be used until it is set.")
    st.markdown("#### 🎙️ Import External Voiceover (WAV/MP3)")
    setting(p, "auto_trim_silence", "toggle", "Compress long voiceover silences before alignment",
            help="Keeps 0.28 seconds of any silent gap longer than 0.65 seconds. The imported source file is preserved.")
    voiceover_upload = st.file_uploader(
        "Import External Voiceover (WAV/MP3)",
        type=["wav", "mp3"],
        key=f"tf_{p.id}_voiceover_upload",
        help="Uses your imported narration in the final mix instead of synthesizing scene voices.",
    )
    if voiceover_upload is not None and st.button("Use imported voiceover", disabled=running):
        try:
            p.settings["external_voiceover_path"] = _save_upload(
                p, voiceover_upload, "audio", "external_voiceover"
            )
            p.save()
            try:
                alignment_source = Path(p.settings["external_voiceover_path"])
                if s.get("auto_trim_silence", False):
                    alignment_source = audio.trim_silence(alignment_source, p.dir / "work" / "trimmed_voiceover")
                aligned = alignment.align_project_audio(
                    alignment_source, p.dir,
                    language={"English": "en", "Hindi": "hi"}.get(s.get("language", "English")),
                    log=p.log, force=True, model_size=str(s.get("alignment_model", "tiny")),
                )
                _flash(f"Word alignment saved ({len(aligned)} words)")
            except Exception as align_error:
                _flash(f"Voiceover imported, but alignment failed: {align_error}", "error")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not import voiceover: {exc}")
    setting(p, "alignment_model", "select", "Local Whisper fallback model",
            options=["tiny", "base", "small"],
            help="Runs on CPU with int8 quantization; larger models improve accuracy but take more time and memory.")
    external_path = s.get("external_voiceover_path", "")
    if external_path:
        st.caption("Imported narration replaces generated voices. Extend the project timeline if needed; longer audio is not silently truncated.")
        if Path(external_path).exists():
            st.caption(f"Imported narration: {Path(external_path).name}")
            st.audio(external_path)
            if st.button("Rebuild word alignment", disabled=running):
                try:
                    alignment_source = Path(external_path)
                    if s.get("auto_trim_silence", False):
                        alignment_source = audio.trim_silence(
                            alignment_source, p.dir / "work" / "trimmed_voiceover"
                        )
                    aligned = alignment.align_project_audio(
                        alignment_source, p.dir,
                        language={"English": "en", "Hindi": "hi"}.get(s.get("language", "English")),
                        log=p.log, force=True, model_size=str(s.get("alignment_model", "tiny")),
                    )
                    st.success(f"Saved word timestamps for {len(aligned)} words.")
                except Exception as exc:
                    st.error(f"Could not align imported voiceover: {exc}")
        else:
            st.error(f"Imported voiceover file is missing: {external_path}")
        if st.button("Remove imported voiceover", disabled=running):
            p.settings["external_voiceover_path"] = ""
            p.save()
            st.rerun()
    plan = p.plan
    script = "\n\n".join(
        line
        for scene in (plan.scenes if plan else [])
        for line in ([scene.narration.strip()] + [dialogue.line.strip() for dialogue in scene.dialogue])
        if line
    )
    if script:
        words = script.split()
        script_blocks = "\n\n".join(
            f"Chunk {index + 1}\n" + " ".join(words[start:start + 200])
            for index, start in enumerate(range(0, len(words), 200))
        )
        with st.expander("📋 Copy Chunked Script (200-word blocks)"):
            st.caption("Use the code block's copy button, then generate each block in your free external voice tool.")
            st.code(script_blocks, language=None, height=260)
    st.markdown("#### 🎼 Soundtrack")
    with st.expander("🎼 AI Original Music Composer & Soundtrack Design", expanded=True):
        styles = st.multiselect(
            "Professional composition styles",
            ai_music_director.COMPOSITION_STYLES,
            default=s.get("soundtrack_styles", []),
            key=f"tf_{p.id}_soundtrack_styles",
        )
        natural_language = st.text_area(
            "Describe the music you want",
            value=s.get("soundtrack_natural_language", ""),
            placeholder="Peaceful warm piano and strings, with a hopeful final resolution.",
            key=f"tf_{p.id}_soundtrack_language",
        )
        p1, p2, p3, p4 = st.columns(4)
        calmness = p1.slider("Calmness", 0.0, 1.0, float(s.get("soundtrack_calmness", 0.75)), 0.05)
        warmth = p2.slider("Emotional warmth", 0.0, 1.0, float(s.get("soundtrack_warmth", 0.75)), 0.05)
        beauty = p3.slider("Beauty", 0.0, 1.0, float(s.get("soundtrack_beauty", 0.85)), 0.05)
        uplift = p4.slider("Uplifting", 0.0, 1.0, float(s.get("soundtrack_uplift", 0.55)), 0.05)
        p5, p6, p7, p8 = st.columns(4)
        dramatic = p5.slider("Dramatic", 0.0, 1.0, float(s.get("soundtrack_dramatic", 0.55)), 0.05)
        density = p6.slider("Instrument density", 0.0, 1.0, float(s.get("soundtrack_density", 0.55)), 0.05)
        activity = p7.slider("Rhythmic activity", 0.0, 1.0, float(s.get("soundtrack_activity", 0.35)), 0.05)
        complexity = p8.slider("Complexity", 0.0, 1.0, float(s.get("soundtrack_complexity", 0.45)), 0.05)
        tempo = st.slider("Tempo (BPM)", 48, 120,
                          int(s.get("soundtrack_tempo", 82)), 1,
                          key=f"tf_{p.id}_soundtrack_tempo")
        if st.button("Compose project music brief", key=f"tf_{p.id}_compose_music_brief"):
            brief = ai_music_director.create_music_brief(p, natural_language, styles)
            brief.update({
                "calmness": calmness, "emotional_warmth": warmth, "beauty": beauty,
                "uplifting_intensity": uplift, "dramatic_intensity": dramatic,
                "instrument_density": density, "rhythmic_activity": activity,
                "musical_complexity": complexity, "tempo": tempo,
            })
            p.data["music_brief_candidates"] = [brief]
            p.data["original_music"] = ai_music_director.save_music_identity(
                p, brief, ai_music_director.create_scene_arrangement(p, brief),
            )
            p.settings["soundtrack_styles"] = list(styles)
            p.settings["soundtrack_natural_language"] = natural_language
            p.settings.update({
                "soundtrack_calmness": calmness, "soundtrack_warmth": warmth,
                "soundtrack_beauty": beauty, "soundtrack_uplift": uplift,
                "soundtrack_dramatic": dramatic, "soundtrack_density": density,
                "soundtrack_activity": activity, "soundtrack_complexity": complexity,
                "soundtrack_tempo": tempo,
            })
            p.save()
            st.success("Project-specific musical identity created.")
        identity = p.data.get("original_music")
        if identity:
            st.caption(
                f"Approved identity · {identity.get('key', '')} · "
                f"{identity.get('tempo', '')} BPM · "
                f"{', '.join(identity.get('styles', []))}"
            )
            st.json({
                "chord_progression": identity.get("chord_progression"),
                "instruments": identity.get("instruments"),
                "arrangement": identity.get("arrangement"),
                "provider": identity.get("provider"),
                "model": identity.get("model"),
                "estimated_cost_usd": identity.get("estimated_cost_usd", 0.0),
            })
        if st.button("Generate 3 original arrangement previews",
                     key=f"tf_{p.id}_music_candidates", disabled=running):
            brief = p.data.get("original_music") or ai_music_director.create_music_brief(p, natural_language, styles)
            candidates = []
            for index in range(3):
                candidate_brief = ai_music_director.revise_brief_after_similarity(brief, index + 1)
                candidate = ai_music_director.generate_candidate_audio(
                    p, candidate_brief,
                    p.dir / "music_candidates" / f"candidate-{index + 1}.wav",
                    seed_variant=index,
                )
                if Path(candidate["path"]).is_file():
                    analysis = ai_music_director.analyze_audio(Path(candidate["path"]))
                    candidate.update(analysis)
                    candidate["metadata"] = ai_music_director.metadata_fingerprint(candidate_brief)
                    candidate["uniqueness"] = ai_music_director.check_uniqueness(
                        candidate,
                        float(s.get("music_uniqueness_threshold", 0.82)),
                    )
                candidates.append(candidate)
            p.data["music_candidates"] = candidates
            p.save()
        for candidate in p.data.get("music_candidates", [])[-3:]:
            if candidate.get("path") and Path(candidate["path"]).is_file():
                cols = st.columns([3, 1])
                with cols[0]:
                    st.audio(candidate["path"])
                    st.caption(
                        f"{candidate.get('provider')} · {candidate.get('model')} · "
                        f"${float(candidate.get('estimated_cost_usd', 0.0)):.2f}"
                    )
                with cols[1]:
                    uniqueness = candidate.get("uniqueness") or {}
                    st.caption("Unique candidate" if uniqueness.get("approved") else "Similarity warning")
                    if st.button("Approve", key=f"tf_{p.id}_approve_{candidate['track_id']}"):
                        approved = ai_music_director.approve_track(
                            p,
                            candidate["brief"],
                            Path(candidate["path"]),
                            provider=candidate["provider"],
                            model=candidate["model"],
                            threshold=float(s.get("music_uniqueness_threshold", 0.82)),
                        )
                        if approved["status"] == "approved":
                            ai_music_director.save_music_identity(
                                p, candidate["brief"],
                                ai_music_director.create_scene_arrangement(p, candidate["brief"]),
                            )
                            st.success("Approved soundtrack identity saved.")
                            st.rerun()
                        else:
                            st.error("Rejected by the uniqueness database: " +
                                     "; ".join(
                                         str(match["failed_checks"])
                                         for match in approved["uniqueness"].get("matches", [])
                                     ))
    threshold = st.slider(
        "Cross-project uniqueness threshold",
        0.50, 0.98, float(s.get("music_uniqueness_threshold", 0.82)), 0.01,
        help="Higher values allow less similar music; this database is heuristic, not a mathematical guarantee.",
        key=f"tf_{p.id}_music_uniqueness_threshold",
    )
    if threshold != float(s.get("music_uniqueness_threshold", 0.82)):
        p.settings["music_uniqueness_threshold"] = threshold
        p.save()
    with st.expander("📚 Music History & Uniqueness", expanded=False):
        database = ai_music_director.load_uniqueness_db()
        tracks = database["tracks"]
        st.caption(f"{len(tracks)} approved AI-generated track record(s) across restarts.")
        if tracks:
            history_rows = [{
                "Track": track["track_id"],
                "Project": track["project_id"],
                "Date": track["creation_date"],
                "Provider": track["provider"],
                "Model": track["model"],
                "Tempo": track["metadata"]["tempo"],
                "Key": track["metadata"]["key"],
                "Instruments": ", ".join(track["metadata"]["instrumentation"]),
                "Warning": "approved" if track["status"] == "approved" else track["status"],
            } for track in tracks[-100:]]
            st.dataframe(history_rows, hide_index=True, width="stretch")
            track_ids = [track["track_id"] for track in tracks]
            if len(track_ids) >= 2:
                ca, cb = st.columns(2)
                left_id = ca.selectbox("Compare track A", track_ids,
                                       key=f"tf_{p.id}_music_compare_a")
                right_id = cb.selectbox("Compare track B", track_ids,
                                        index=min(1, len(track_ids) - 1),
                                        key=f"tf_{p.id}_music_compare_b")
                if st.button("Compare two tracks", key=f"tf_{p.id}_music_compare"):
                    left = next(track for track in tracks if track["track_id"] == left_id)
                    right = next(track for track in tracks if track["track_id"] == right_id)
                    st.json(ai_music_director.compare_tracks(left, right))
        st.caption("Uploaded and manually licensed music is handled separately and is not added to AI uniqueness records.")
    m1, m2 = st.columns(2)
    with m1:
        setting(p, "music_mood", "select", "Music mood", options=["auto"] + cinema.MUSIC_MOODS,
                format_func=lambda m: f"Auto ({plan.music_mood if plan else 'from story'})" if m == "auto" else m.title())
        setting(
            p, "local_music_generator", "select", "Optional local music generator",
            options=["none", "acestep"],
            format_func=lambda value: "Built-in procedural score" if value == "none" else "ACE-Step 1.5 (local REST)",
        )
        if s.get("local_music_generator") == "acestep" and not config.secret("ACESTEP_URL"):
            st.warning("ACESTEP_URL is not configured; final rendering will log the failure and use the built-in score.")
        up = st.file_uploader("…or upload your own music (mp3/wav/m4a, looped and ducked)", type=["mp3", "wav", "m4a", "ogg"],
                              key=f"tf_{p.id}_music_up")
        if up is not None and st.button("Use uploaded music", disabled=running):
            p.settings["music_path"] = _save_upload(p, up, "audio", "music")
            p.save()
            st.rerun()
        if s.get("music_path"):
            st.caption(f"Using uploaded track: {Path(s['music_path']).name}")
            st.audio(s["music_path"])
            if st.button("Remove uploaded music", disabled=running):
                p.settings["music_path"] = ""
                p.save()
                st.rerun()
        if st.button("🎼 Generate a different score", disabled=running):
            with p.lock:
                p.settings["music_variation"] = int(p.settings.get("music_variation", 0) or 0) + 1
            p.save()
            st.session_state.pop("tf_prev_score", None)
            st.rerun()
        if st.button("▶ Preview generated score", disabled=running):
            mood = s["music_mood"] if s["music_mood"] not in ("auto", "none") else (plan.music_mood if plan else "epic")
            seed = jobs._music_seed(p.id, int(s.get("music_variation", 0)))
            with st.spinner(f"Composing a {mood} score…"):
                out = config.CACHE_DIR / "audio" / f"preview_{mood}_{seed}.wav"
                try:
                    identity = p.data.get("original_music")
                    brief = dict(identity) if identity else ai_music_director.create_music_brief(p)
                    if s.get("local_music_generator") == "acestep":
                        generated = audio.generate_ace_music(
                            out, 24.0, mood, prompt=brief["prompt"], seed=seed,
                        )
                        provider = "ACE-Step 1.5"
                        model = "ACE-Step 1.5"
                    else:
                        generated = audio.build_music(
                            out, 24.0, mood, [(0, 8, "calm"), (8, 16, "build"), (16, 24, "climax")],
                            seed=seed,
                        )
                        provider = "built-in-procedural"
                        model = "TubeForge harmonic-sequencer"
                    candidate = ai_music_director.analyze_audio(generated)
                    candidate["metadata"] = ai_music_director.metadata_fingerprint(brief)
                    candidate["project_id"] = p.id
                    uniqueness = ai_music_director.check_uniqueness(
                        candidate, float(s.get("music_uniqueness_threshold", 0.82)),
                    )
                    st.session_state["tf_prev_score"] = str(generated)
                    st.caption(
                        f"{provider} · {model} · "
                        f"{'uniqueness check clear' if uniqueness['approved'] else 'similarity warning'}"
                    )
                except Exception as exc:
                    st.error(f"Could not preview the selected score generator: {exc}")
        if st.session_state.get("tf_prev_score") and Path(st.session_state["tf_prev_score"]).exists():
            st.audio(st.session_state["tf_prev_score"])
        st.caption("The score is composed locally: layered pads, chord voicings, arpeggios and mood-specific percussion "
                   "follow each scene's cue. Each project gets its own variation; use “Generate a different score” to "
                   "change key, tempo and chord order. For orchestral or higher-fidelity music, upload a licensed track.")
    with m2:
        setting(p, "voice_vol", "slider", "Voice volume", min_value=0.2, max_value=2.0, step=0.05)
        setting(p, "music_vol", "slider", "Music volume", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "fx_vol", "slider", "Ambience & SFX volume", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "duck", "slider", "Duck music under voice", min_value=0.0, max_value=1.0, step=0.05)
        setting(p, "duck_db", "slider", "Music below narration (dB)", min_value=-26.0, max_value=-22.0, step=0.5)
        setting(p, "loudness", "slider", "Loudness target (LUFS)", min_value=-23.0, max_value=-9.0, step=0.5)
        setting(p, "ambience_on", "toggle", "Scene ambience (rain, city, wind…)")
        setting(p, "sfx_on", "toggle", "Scene sound effects (whoosh, impact…)")
        setting(p, "local_foley", "toggle", "Optional local MMAudio foley generation")
        setting(
            p, "auto_synced_foley", "toggle", "Batch-generate clip-synced Foley for every scene",
            help="Sends scene clips and prompts only to your explicitly configured loopback MMAUDIO_URL service.",
        )
        if (s.get("local_foley") or s.get("auto_synced_foley")) and not config.secret("MMAUDIO_URL"):
            st.warning("MMAUDIO_URL is not configured; rendering will use built-in sound effects.")
    audio_plan = p.plan
    if audio_plan and audio_plan.scenes:
        st.markdown("#### 🎚️ Per-scene edit and acoustic space")
        st.caption("Use 0 dB room tone for the subtle automatic bed. J-cuts are clamped to avoid prior dialogue.")
        import pandas as pd
        scene_audio_rows = [{
            "Scene": scene.title or f"Scene {index + 1}",
            "J-cut (s)": scene.audio_lead_in_sec,
            "L-cut (s)": scene.audio_trail_out_sec,
            "Room tone (dB)": scene.room_tone_db,
            "Pan": scene.stereo_pan,
            "Acoustic space": scene.acoustic_space,
        } for index, scene in enumerate(audio_plan.scenes)]
        edited_scene_audio = st.data_editor(
            pd.DataFrame(scene_audio_rows),
            column_config={
                "Scene": st.column_config.TextColumn(disabled=True),
                "J-cut (s)": st.column_config.NumberColumn(min_value=0.0, max_value=2.0, step=0.05),
                "L-cut (s)": st.column_config.NumberColumn(min_value=0.0, max_value=3.0, step=0.05),
                "Room tone (dB)": st.column_config.NumberColumn(min_value=-80.0, max_value=0.0, step=1.0),
                "Pan": st.column_config.NumberColumn(min_value=-1.0, max_value=1.0, step=0.05),
                "Acoustic space": st.column_config.SelectboxColumn(
                    options=["auto"] + list(audio.ACOUSTIC_SPACES),
                ),
            },
            hide_index=True, width="stretch", disabled=running,
            key=f"tf_{p.id}_scene_audio_{p.data.get('rev', 0)}",
        )
        if st.button("Apply scene audio edits", disabled=running, key=f"tf_{p.id}_apply_scene_audio"):
            for scene, (_, row) in zip(audio_plan.scenes, edited_scene_audio.iterrows()):
                scene.audio_lead_in_sec = float(row["J-cut (s)"])
                scene.audio_trail_out_sec = float(row["L-cut (s)"])
                scene.room_tone_db = float(row["Room tone (dB)"])
                scene.stereo_pan = float(row["Pan"])
                scene.acoustic_space = str(row["Acoustic space"])
            p.set_plan(audio_plan)
            p.save()
            st.success("Per-scene audio edits saved.")
    st.markdown("#### 🔈 Sound library preview")
    a1, a2 = st.columns(2)
    amb = a1.selectbox("Ambience", [a for a in cinema.AMBIENCES if a != "none"], key="tf_amb_prev")
    if a1.button("▶ Play ambience"):
        st.session_state["tf_prev_amb"] = str(audio.ambience_loop(amb))
    if st.session_state.get("tf_prev_amb"):
        a1.audio(st.session_state["tf_prev_amb"])
    fx = a2.selectbox("Sound effect", [x for x in cinema.SFX if x != "none"], key="tf_fx_prev")
    if a2.button("▶ Play effect"):
        st.session_state["tf_prev_fx"] = str(audio.sfx(fx))
    if st.session_state.get("tf_prev_fx"):
        a2.audio(st.session_state["tf_prev_fx"])


def _thumbnail_lab_panel(p: jobs.Project, out: dict, running: bool) -> None:
    sources = out.get("thumbnails_png") or out.get("thumbnails") or [out.get("thumbnail")]
    sources = [Path(source) for source in sources if source and Path(source).is_file()][:3]
    if not sources:
        return
    with st.expander("🧪 Thumbnail Lab · YouTube Mobile Feed Simulator", expanded=False):
        cutout = setting(
            p, "thumbnail_cutout", "toggle", "Foreground cutout + rim glow + blurred backdrop",
            help="Optional rembg cutout. Install requirements-pro-optional.txt; missing rembg keeps the original thumbnail.",
        )
        mode = st.radio("Feed appearance", ["dark", "light"], horizontal=True,
                        format_func=lambda value: f"{value.title()} mode")
        previews = []
        warnings = []
        for source in sources:
            try:
                preview, warning = thumbnail_lab.process_thumbnail(
                    source, p.dir / "final" / "thumbnail_lab_cache", cutout_glow=cutout,
                )
                previews.append(preview)
                if warning:
                    warnings.append(warning)
            except Exception as exc:
                st.error(f"Could not process {source.name}: {exc}")
        if warnings:
            st.warning(" · ".join(dict.fromkeys(warnings)))
        if previews:
            columns = st.columns(len(previews))
            for index, (column, preview) in enumerate(zip(columns, previews), 1):
                column.caption(f"Variant {index} · 168×94 px")
                column.image(thumbnail_lab.mobile_preview(preview, mode), width="stretch")
                with open(preview, "rb") as image_file:
                    column.download_button(
                        "Download Lab variant", image_file, file_name=preview.name, mime="image/jpeg",
                        key=f"tf_{p.id}_lab_download_{index}",
                    )
            out["thumbnail_lab"] = [str(path) for path in previews]
            p.data["outputs"] = out
            p.save(force=False)
            st.caption("Simulated video cards use local placeholder metadata. Preview images are cached by source hash.")


def _mla_dub_panel(p: jobs.Project, out: dict, running: bool) -> None:
    with st.expander("🌐 Generate Multi-Language Dub Pack", expanded=False):
        st.caption("Translates and synthesizes per scene, then reuses the cached music/SFX stem. Video is not re-rendered. "
                   "Translation uses configured text providers; local Qwen3-TTS is the default for languages without "
                   "a configured Kokoro/Sarvam voice.")
        language = st.selectbox("Dub language", list(mla_dubbing.LANGUAGES),
                                key=f"tf_{p.id}_mla_language")
        engine_options = ["auto", "kokoro", "sarvam", "qwen3_tts", "chatterbox", "dia", "edge"]
        engine = st.selectbox(
            "Dub voice engine", engine_options,
            format_func=lambda value: "Automatic (Kokoro / Sarvam / local Qwen3-TTS)" if value == "auto"
            else tts.TTS_ENGINES.get(value, value),
            key=f"tf_{p.id}_mla_engine",
        )
        selected_engine = engine
        if selected_engine == "auto":
            selected_engine = {"English": "kokoro", "Hindi": "sarvam"}.get(language, "qwen3_tts")
        voices = tts.voice_options(language, selected_engine)
        voice_ids = [value for value, _ in voices]
        selected_voice = st.selectbox(
            "Dub voice", voice_ids or [""],
            format_func=lambda value: dict(voices).get(value, value),
            key=f"tf_{p.id}_mla_voice_{language}_{selected_engine}",
            disabled=not voice_ids,
        )
        edge_draft = False
        if engine == "edge":
            edge_draft = st.checkbox(
                "I understand Edge TTS is draft-only; generate a draft dub",
                key=f"tf_{p.id}_mla_edge_draft",
            )
        if selected_engine == "qwen3_tts" and not config.secret("QWEN3_TTS_URL"):
            st.info("QWEN3_TTS_URL is not configured. This dub language needs a local multilingual voice bridge.")
        if selected_engine == "chatterbox":
            st.caption("Chatterbox requires an explicitly consented reference WAV in the Audio page.")
        if st.button("Generate Multi-Language Dub Pack", disabled=running or not p.plan,
                     key=f"tf_{p.id}_mla_generate"):
            started = jobs.MANAGER.start_task(
                p, "mla_dub",
                lambda project, event: mla_dubbing.generate_pack(
                    project, language, engine=engine, voice=selected_voice,
                    allow_edge_draft=edge_draft, log=project.log, should_cancel=event.is_set,
                ),
            )
            if started:
                st.session_state[f"tf_was_running_{p.id}"] = True
                st.rerun()
            st.warning("Another job is already running for this project.")
        packs = (out.get("dubs") or {})
        for pack_language, files in packs.items():
            if not isinstance(files, dict):
                continue
            audio_path = files.get("audio")
            subtitle_path = files.get("srt")
            if audio_path and Path(audio_path).is_file():
                st.markdown(f"**{pack_language}**")
                st.audio(audio_path)
                with open(audio_path, "rb") as audio_file:
                    st.download_button(
                        f"Download {pack_language} audio", audio_file, file_name=Path(audio_path).name,
                        mime="audio/wav", key=f"tf_{p.id}_dub_audio_{mla_dubbing.LANGUAGES.get(pack_language, pack_language)}",
                    )
            if subtitle_path and Path(subtitle_path).is_file():
                with open(subtitle_path, "rb") as subtitle_file:
                    st.download_button(
                        f"Download {pack_language} subtitles", subtitle_file,
                        file_name=Path(subtitle_path).name, mime="text/plain",
                        key=f"tf_{p.id}_dub_srt_{mla_dubbing.LANGUAGES.get(pack_language, pack_language)}",
                    )


def page_render() -> None:
    p = _project()
    plan = p.plan if p else None
    if not p:
        st.info("Create a project first.")
        return
    running = _running(p)
    s = p.settings
    with st.expander("✨ Professional cinematic enhancement", expanded=False):
        preset = st.selectbox(
            "Enhancement preset", list(advanced_features.ENHANCEMENT_PRESETS),
            key=f"tf_{p.id}_advanced_enhancement_preset",
        )
        if preset != s.get("advanced_enhancement_preset", "Natural cinematic"):
            s["advanced_enhancement_preset"] = preset
            p.save()
        enabled = st.toggle(
            "Enable enhancement for this render",
            value=bool(s.get("advanced_enhancement_enabled", False)),
            key=f"tf_{p.id}_advanced_enhancement_enabled",
            disabled=running,
        )
        if enabled != bool(s.get("advanced_enhancement_enabled", False)):
            s["advanced_enhancement_enabled"] = enabled
            p.save()
        try:
            spec = advanced_features.enhancement_filter(preset)
            st.caption(
                f"Preview filter: {spec['ffmpeg_filter']} · "
                "Native resolution is retained unless the optional Vulkan upscaler is installed."
            )
            tools = render.detect_vulkan_tools()
            st.caption(
                "Optional Vulkan: "
                f"Real-ESRGAN {'available' if tools['realesrgan'] else 'not found'} · "
                f"RIFE {'available' if tools['rife'] else 'not found'}"
            )
        except ValueError as exc:
            st.error(str(exc))
    out = p.data.get("outputs") or {}
    _visual_qa_panel(p)
    audit = jobs.monetization_audit(p)
    with st.expander("✅ Pre-render Monetization & Quality Audit", expanded=not audit["passed"]):
        st.caption("Non-blocking readiness checks. AI disclosure helper: " + audit["ai_disclosure"])
        st.dataframe([{"Check": row["name"], "Status": "✅ ready" if row["passed"] else "⚠ review",
                       "Details": row["detail"]} for row in audit["checks"]],
                     hide_index=True, width="stretch")
        st.caption("Audio measurements are configuration targets here; verify the final file with loudness analysis "
                   "before publishing.")
    with st.expander("🎚️ Soundtrack mastering & stems", expanded=False):
        master_mix = out.get("master_mix")
        if master_mix and Path(master_mix).is_file():
            try:
                mastering = ai_music_director.analyze_mastering(
                    Path(master_mix), float(s.get("loudness", -14.0)),
                )
                st.caption(
                    f"Master: {mastering['status']} · "
                    f"{mastering['checks']['rms_db']} dB RMS · "
                    f"{mastering['checks']['peak_headroom_db']} dB peak headroom"
                )
                for issue in mastering["issues"]:
                    st.warning(issue)
                st.audio(master_mix)
            except (RuntimeError, OSError, ValueError) as exc:
                st.warning(f"Technical mastering preview unavailable: {exc}")
        stems = [
            ("narration_stem", "Narration"),
            ("music_sfx_stem", "Music + SFX"),
            ("master_mix", "Master mix"),
        ]
        available = [(key, label) for key, label in stems
                     if out.get(key) and Path(out[key]).is_file()]
        if available:
            cols = st.columns(len(available))
            for col, (key, label) in zip(cols, available):
                path = out[key]
                with open(path, "rb") as fh:
                    col.download_button(
                        f"⬇️ {label}",
                        fh,
                        file_name=Path(path).name,
                        mime="audio/wav",
                        key=f"tf_{p.id}_download_{key}",
                    )
        st.caption(
            "Instrument stems are available only when a tested model returns them or a tested separation "
            "workflow creates them. Current narration and music+SFX exports are real mixed stems."
        )
    if out.get("video") and Path(out["video"]).exists():
        st.markdown(f"### 🎉 {_esc(plan.title if plan else 'Your film')}")
        v1, v2 = st.columns([3, 1])
        v1.video(out["video"])
        with v2:
            st.metric("Duration", _fmt_time(out.get("duration", 0)))
            st.caption(f"{out.get('width')}×{out.get('height')} · {s['fps']} fps · {s['format']}")
            if out.get("thumbnail") and Path(out["thumbnail"]).exists():
                st.image(out["thumbnail"], caption="Thumbnail")
        if out.get("short") and Path(out["short"]).exists():
            with st.expander("📱 Shorts / Reels teaser (9:16)", expanded=False):
                sc1, sc2 = st.columns([1, 2])
                sc1.video(out["short"])
                with open(out["short"], "rb") as fh:
                    sc2.download_button("⬇️ Download teaser", fh, file_name=Path(out["short"]).name, mime="video/mp4",
                                        key="tf_dl_short")
                sc2.caption("Post it as a Short/Reel/TikTok and link the full film.")
        extra = [t for t in (out.get("thumbnails") or [])[1:] if Path(t).exists()]
        if extra:
            with st.expander(f"🖼️ Thumbnail variants ({len(extra) + 1})", expanded=False):
                tc = st.columns(len(extra) + 1)
                for ti, tpath in enumerate([out["thumbnail"]] + extra):
                    tc[ti].image(tpath)
                    with open(tpath, "rb") as fh:
                        tc[ti].download_button("⬇️", fh, file_name=Path(tpath).name, mime="image/jpeg",
                                               key=f"tf_dl_thumb_{ti}", width="stretch")
        png_thumbnails = [path for path in out.get("thumbnails_png", []) if Path(path).is_file()]
        if png_thumbnails:
            with st.expander(f"🧩 A/B hook thumbnails (PNG · {len(png_thumbnails)} variants)", expanded=False):
                thumb_cols = st.columns(len(png_thumbnails))
                for index, path in enumerate(png_thumbnails):
                    thumb_cols[index].image(path)
                    with open(path, "rb") as png_file:
                        thumb_cols[index].download_button(
                            "Download PNG", png_file, file_name=Path(path).name, mime="image/png",
                            key=f"tf_dl_thumb_png_{index}",
                        )
        d = st.columns(7)
        for col, key, lab, mime in ((d[0], "video", "⬇️ Video", "video/mp4"), (d[1], "srt", "⬇️ Subtitles (SRT)", "text/plain"),
                                    (d[2], "vtt", "⬇️ Subtitles (VTT)", "text/vtt"),
                                    (d[3], "thumbnail", "⬇️ Thumbnail", "image/jpeg"),
                                    (d[4], "metadata", "⬇️ YouTube metadata", "text/plain")):
            f = out.get(key)
            if f and Path(f).exists():
                with open(f, "rb") as fh:
                    col.download_button(lab, fh, file_name=Path(f).name, mime=mime, width="stretch",
                                        key=f"tf_dl_{key}")
        if out.get("otio") and Path(out["otio"]).is_file():
            with open(out["otio"], "rb") as timeline_file:
                d[5].download_button("⬇️ OTIO timeline", timeline_file,
                                     file_name=Path(out["otio"]).name,
                                     mime="application/vnd.opentimelineio+json",
                                     width="stretch", key="tf_dl_otio")
        if d[6].button("📦 Build project package", width="stretch", disabled=running):
            with st.spinner("Zipping film, subtitles, plan and every scene asset…"):
                st.session_state[f"tf_zip_{p.id}"] = str(jobs.package_zip(p))
        zp = st.session_state.get(f"tf_zip_{p.id}")
        if zp and Path(zp).exists():
            with open(zp, "rb") as fh:
                st.download_button("⬇️ Download project package (.zip)", fh, file_name=Path(zp).name,
                                   mime="application/zip", key="tf_dl_zip")
        stems = [
            ("narration_stem", "Narration stem"),
            ("music_sfx_stem", "Music + SFX stem"),
            ("master_mix", "Master mix"),
        ]
        if any(out.get(key) and Path(out[key]).is_file() for key, _ in stems):
            with st.expander("🎚️ Separated audio stems"):
                columns = st.columns(len(stems))
                for column, (key, label) in zip(columns, stems):
                    path = out.get(key)
                    if path and Path(path).is_file():
                        with open(path, "rb") as audio_file:
                            column.download_button(
                                label, audio_file, file_name=Path(path).name, mime="audio/wav",
                                key=f"tf_download_{key}",
                            )
        _thumbnail_lab_panel(p, out, running)
        _mla_dub_panel(p, out, running)
        if out.get("description") or (plan and (plan.youtube_title or plan.youtube_description)):
            with st.expander("📺 YouTube Video Title, Description & Tags (Ready to Copy)", expanded=True):
                if plan and (plan.youtube_title or plan.title):
                    st.markdown("**Suggested YouTube Title:**")
                    st.code(plan.youtube_title or plan.title, language=None)
                if out.get("description"):
                    st.markdown("**YouTube Description (with Chapters & Hashtags):**")
                    st.code(out["description"], language=None)
                elif plan and plan.youtube_description:
                    st.markdown("**YouTube Description:**")
                    st.code(plan.youtube_description, language=None)
                if plan and plan.tags:
                    st.markdown("**YouTube Tags:**")
                    st.code(", ".join(plan.tags), language=None)
                if out.get("pinned_comment"):
                    st.markdown("**Pinned Comment:**")
                    st.code(out["pinned_comment"], language=None)
        if out.get("video") and Path(out["video"]).is_file():
            with st.expander("YouTube upload metadata"):
                setting(p, "youtube_category_id", "text", "YouTube category ID", placeholder="27")
                setting(p, "youtube_default_language", "text", "Default language (ISO 639-1)",
                        placeholder="en")
                setting(p, "youtube_contains_synthetic_media", "toggle",
                        "Contains realistic AI-generated or altered content (YouTube disclosure)")
                st.caption("Default is enabled after generated AI visuals or voices are used. This is a disclosure "
                           "setting, not a legal or policy-compliance determination.")
                setting(p, "youtube_publish_at", "text",
                        "Optional schedule time (ISO 8601; private until then)", placeholder="2027-01-01T00:00:00Z")
                setting(p, "youtube_disclosure_acknowledged", "toggle",
                        "I reviewed YouTube's synthetic-media disclosure requirements")
                setting(p, "youtube_playlist_title", "text", "Optional YouTube playlist title")
            if st.button("Upload as PRIVATE YouTube draft", disabled=running,
                         key=f"tf_{p.id}_youtube_upload"):
                if s.get("youtube_contains_synthetic_media") and not s.get("youtube_disclosure_acknowledged"):
                    st.error("Synthetic-media disclosure must be acknowledged before YouTube upload.")
                    return
                client = Path(config.youtube_client_secret_path())
                token = config.CACHE_DIR / "youtube" / "token.json"
                try:
                    video_id = youtube_upload.upload_private_draft(
                        Path(out["video"]), client, token,
                        title=(plan.youtube_title or plan.title) if plan else "TubeForge video",
                        description=out.get("description", ""),
                        tags=plan.tags if plan else [],
                        thumbnail=Path(out["thumbnail"]) if out.get("thumbnail") else None,
                        captions_srt=Path(out["srt"]) if out.get("srt") else None,
                        caption_language={"Hindi": "hi", "English": "en"}.get(s.get("language", "English"), "en"),
                        category_id=s.get("youtube_category_id", "27"),
                        default_language=s.get("youtube_default_language", ""),
                        contains_synthetic_media=bool(s.get("youtube_contains_synthetic_media", False)),
                        publish_at=s.get("youtube_publish_at", ""),
                    )
                    st.success(f"Uploaded as private draft: https://www.youtube.com/watch?v={video_id}")
                    playlist_title = s.get("youtube_playlist_title", "").strip()
                    if playlist_title:
                        try:
                            playlist_id = youtube_upload.insert_playlist(
                                [video_id], client, token, playlist_title,
                                description=(plan.youtube_description if plan else "")[:5000],
                            )
                            st.success(f"Added private draft to playlist: {playlist_id}")
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Video uploaded, but adding it to the playlist failed: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Private YouTube upload failed: {exc}")
        st.divider()
    _autoclip_panel(p, running)
    _export_presets_panel(p, running)
    st.markdown("#### 📐 Export settings")
    c1, c2, c3 = st.columns(3)
    with c1:
        setting(p, "aspect", "select", "Format / aspect", options=list(cinema.ASPECTS))
        setting(p, "resolution", "select", "Resolution", options=list(cinema.RESOLUTIONS))
    with c2:
        setting(p, "fps", "select", "Frame rate", options=cinema.FPS_OPTIONS)
        setting(p, "format", "select", "File format", options=list(cinema.FORMATS))
    with c3:
        setting(p, "quality", "select", "Quality", options=list(cinema.QUALITY))
        setting(p, "workers", "slider", "Parallel asset tasks", min_value=1, max_value=6, step=1,
                help="Concurrent scene asset preparation tasks.")
    enc_col, proc_col = st.columns(2)
    with enc_col:
        setting(p, "encoding_mode", "select", "Video encoding",
                options=["auto", "cpu"],
                format_func=lambda value: "Auto (Hardware Preferred)" if value == "auto" else "CPU")
    with proc_col:
        setting(p, "max_render_workers", "slider", "MAX_RENDER_WORKERS (1–4)",
                min_value=1, max_value=4, step=1,
                help="Concurrent scene-render processes; automatically capped by available CPU and RAM.")
    st.markdown("#### 🧪 Optional Vulkan post-processing")
    finish_status = render.neural_finish_status()
    st.caption(
        "Local tools · "
        f"RIFE: {'available' if finish_status['rife']['available'] else 'not installed'} · "
        f"Real-ESRGAN: {'available' if finish_status['realesrgan']['available'] else 'not installed'} · "
        f"CodeFormer: {'available' if finish_status['codeformer']['available'] else 'not configured'}."
    )
    vulkan_col, interpolation_col = st.columns(2)
    with vulkan_col:
        setting(p, "vulkan_upscale", "toggle", "Real-ESRGAN Vulkan x4 upscaling",
                help="Requires realesrgan-ncnn-vulkan in PATH or tools/vulkan. Missing tools fall back to FFmpeg.")
    with interpolation_col:
        setting(p, "frame_interpolation", "select", "RIFE Vulkan interpolation",
                options=["none", "rife-2x", "rife-4x"],
                format_func=lambda value: {"none": "Off", "rife-2x": "2×", "rife-4x": "4×"}[value],
                help="Requires rife-ncnn-vulkan. Missing tools retain the normal FFmpeg frame-rate conversion.")
    neural_blur_col, codeformer_col = st.columns(2)
    with neural_blur_col:
        setting(
            p, "neural_motion_blur", "toggle", "Subtle 180° shutter optical-flow blur",
            help="Uses local OpenCV optical flow in the isolated worker; source clips remain untouched.",
        )
    with codeformer_col:
        setting(
            p, "codeformer_restoration", "toggle", "Optional local CodeFormer face restoration",
            help="Requires CODEFORMER_EXECUTABLE and locally installed weights; it never downloads models.",
        )
        if s.get("codeformer_restoration"):
            setting(p, "codeformer_fidelity", "slider", "CodeFormer fidelity",
                    min_value=0.55, max_value=0.70, step=0.01,
                    help="Capped to 0.55–0.70 to limit plastic-looking skin.")
            if not finish_status["codeformer"]["available"]:
                st.warning(finish_status["codeformer"]["detail"])
    f1, f2 = st.columns(2)
    with f1:
        setting(p, "fade_in", "slider", "Fade in from black (s)", min_value=0.0, max_value=3.0, step=0.1)
    with f2:
        setting(p, "fade_out", "slider", "Fade out to black (s)", min_value=0.0, max_value=4.0, step=0.1)
    st.markdown("#### 🚀 Engagement extras")
    e1, e2, e3 = st.columns(3)
    with e1:
        setting(p, "end_card", "toggle", "Animated end card (title + subscribe)",
                help="A closing card with the film title, your channel badge, a Subscribe button and a call to action.")
        if s.get("end_card", True):
            setting(p, "end_card_len", "slider", "End card length (s)", min_value=3.0, max_value=10.0, step=0.5)
            setting(p, "end_card_cta", "text", "End card call to action",
                    placeholder="Like • Share • Comment what happens next")
    with e2:
        setting(p, "shorts_teaser", "toggle", "Also export a 9:16 Shorts / Reels teaser",
                help="Landscape films only: a vertical teaser with a hook title and a 'Full film' button.")
        if s.get("shorts_teaser", True):
            setting(p, "teaser_len", "slider", "Teaser length (s)", min_value=10.0, max_value=59.0, step=1.0)
    with e3:
        setting(p, "transition_sfx", "toggle", "Whoosh on fast transitions",
                help="Adds a whoosh under whip pans, slides, zooms and flashes.")
        setting(p, "thumb_variants", "toggle", "Extra thumbnail variants (A/B test)")
    W, H, (FW, FH) = jobs.render_size(s)
    interpolation_note = (
        " RIFE interpolation is selected; if its Vulkan tool is unavailable, FFmpeg cadence conversion is used."
        if s.get("frame_interpolation") not in ("", "none", None)
        else " 60 fps changes output cadence and does not invent source motion unless RIFE is selected."
    )
    st.caption(f"Renders at {W}×{H}" + (f", upscaled to {FW}×{FH} with Lanczos + sharpening at export" if (W, H) != (FW, FH)
                                        else "") + ". 4K is an upscale from 1440p." + interpolation_note)
    st.markdown("#### 🖼️ Visual generation")
    e1, e2 = st.columns(2)
    with e1:
        engines = ["auto"] + images.AUTO_ORDER
        if images.engine_available("cf_klein4b")[0]:
            engines.append("cf_klein4b")
        if config.pollinations_key():
            engines.append("pollinations_key")

        def elabel(k):
            if k == "auto":
                return "Auto (best available free engine, with fallbacks)"
            ok, why = images.engine_available(k)
            e = images.ENGINES[k]
            return f"{e.label} · {e.tier}" + ("" if ok else " · unavailable")
        setting(p, "image_engine", "select", "Image engine", options=engines, format_func=elabel)
        if s.get("image_engine") == "cf_klein4b":
            st.warning("FLUX.2 Klein is explicit opt-in for bulk scenes (~1,364 estimated neurons per 1 MP image); "
                       "daily neuron usage is locally budget-guarded.")
        if config.pollinations_key():
            st.caption("Authenticated Pollinations is available as an explicit engine; API-key usage may consume account balance. "
                       "It is not used automatically.")
        setting(p, "allow_stock", "toggle", "Allow stock photos as last-resort fallback (Pexels / Pixabay)")
        setting(p, "negative_global", "text", "Global negative prompt")
    with e2:
        st.markdown("**🎥 Free original motion**")
        st.caption("Each scene gets an original generated frame, then local camera movement, simulated parallax and "
                   "atmosphere. Pexels and Pixabay footage are optional.")
    st.markdown("#### 🎬 Paid / hosted video controls")
    setting(p, "allow_paid_video", "toggle",
            "Enable OpenRouter paid AI video (explicitly opt in; hero scenes only)")
    setting(p, "paid_video_provider", "select", "Paid video provider",
            options=["openrouter"], format_func=lambda k: "OpenRouter (hosted video)")
    setting(p, "ai_video_model", "text", "OpenRouter video model ID")
    setting(p, "ai_video_res", "select", "Estimated resolution",
            options=["360p", "480p", "720p", "768p", "1080p", "2K", "4K"])
    setting(p, "paid_video_budget_usd", "number", "Per-project paid-video budget (USD)",
            min_value=0.0, max_value=10000.0, step=0.25)
    daily_video_budget = cache.video_daily_budget()
    updated_daily_budget = st.number_input(
        "Shared daily video-generation budget (USD)",
        min_value=0.0, max_value=10000.0, step=0.25, value=float(daily_video_budget),
        key="tf_global_daily_video_budget",
        help="Applies across projects on this machine (UTC day). Set to 0 to block paid generation.",
        disabled=running,
    )
    if updated_daily_budget != daily_video_budget:
        cache.set_video_daily_budget(updated_daily_budget)
    if s.get("allow_remote_comfy"):
        setting(p, "remote_comfy_estimate_usd", "number",
                "Estimated cost per remote ComfyUI candidate (USD)",
                min_value=0.0, max_value=10000.0, step=0.25,
                help="Enter a conservative estimate for your remote GPU service; 0 means no paid remote request.")
    eligible_scenes = [sc for sc in (plan.scenes if plan else [])
                       if sc.is_hero_scene and sc.source == "ai_video"]
    estimate_count = len(eligible_scenes)
    estimated_costs = []
    if s.get("allow_paid_video") and s.get("ai_video_model"):
        model = video.model_info(s["ai_video_model"])
        if model:
            aspect = "9:16" if "9:16" in str(s.get("aspect", "")) else "16:9"
            for scene in eligible_scenes:
                params = video.pick_params(model, scene.duration, s.get("ai_video_res", "720p"), aspect)
                cost = video.estimate_cost(model, params["duration"], params["resolution"])
                if cost is not None:
                    estimated_costs.append(cost)
    estimate_usd = round(sum(estimated_costs), 3) if len(estimated_costs) == estimate_count else None
    m1, m2, m3 = st.columns(3)
    m1.metric("Eligible hero clips", estimate_count)
    m2.metric("Visible estimate", f"${estimate_usd:.3f}" if estimate_usd is not None else "Unknown")
    m3.metric("Project budget remaining",
              f"${max(0.0, float(s.get('paid_video_budget_usd', 0.0)) - float(s.get('paid_video_spent_usd', 0.0))):.3f}")
    daily_usage = cache.usage_today()
    st.caption(
        f"Daily video spend: ${float(daily_usage.get('video_usd', 0.0) or 0.0):.3f} / "
        f"${cache.video_daily_budget():.3f} "
        "(shared machine budget, UTC). Free local ComfyUI requests are tracked as zero-cost."
    )
    if estimate_count and estimate_usd is None:
        st.warning("No request will run until pricing can be estimated from the selected model.")
    if estimate_usd is not None and estimate_usd > float(s.get("paid_video_budget_usd", 0.0)):
        st.error("Visible estimate exceeds the per-project budget; all paid calls are blocked.")
    st.markdown("**ComfyUI & manual Flow**")
    setting(p, "comfyui_url", "text", "ComfyUI base URL", placeholder="http://127.0.0.1:8188")
    setting(p, "comfyui_workflow_json", "text", "ComfyUI exported API workflow JSON path")
    setting(p, "comfyui_video_preset", "select", "ComfyUI video workflow profile",
            options=list(comfyui_bridge.preset_labels("video")),
            format_func=lambda key: comfyui_bridge.preset_labels("video")[key])
    setting(p, "comfyui_edit_preset", "select", "Surgical scene-edit profile",
            options=list(comfyui_bridge.preset_labels("image_edit")),
            format_func=lambda key: comfyui_bridge.preset_labels("image_edit")[key])
    setting(p, "comfyui_edit_workflow_json", "text", "Surgical image-edit API workflow path")
    setting(p, "comfyui_lipsync_preset", "select", "Hero lip-sync profile",
            options=list(comfyui_bridge.preset_labels("lipsync")),
            format_func=lambda key: comfyui_bridge.preset_labels("lipsync")[key])
    setting(p, "comfyui_lipsync_workflow_json", "text", "Hero lip-sync API workflow path")
    setting(p, "comfyui_video_edit_preset", "select", "Video edit / outpainting / motion profile",
            options=list(comfyui_bridge.preset_labels("video_edit")),
            format_func=lambda key: comfyui_bridge.preset_labels("video_edit")[key])
    setting(p, "comfyui_video_edit_workflow_json", "text", "Video edit API workflow path")
    st.caption("Profiles patch exported ComfyUI API workflows; install the named model locally and export a matching "
               "API workflow. No model weights or non-commercial checkpoints are bundled.")
    setting(p, "allow_remote_comfy", "toggle",
            "Enable remote ComfyUI tunnel (explicit opt-in; no cost check is invented)")
    setting(p, "strict_loudness_gate", "toggle",
            "Block export unless post-render ebur128 loudness is -15 to -13 LUFS")
    setting(p, "license_unknown_acknowledged", "toggle",
            "Acknowledge and permit export of assets without a complete license record")
    if st.button("Run production preflight", disabled=running, key=f"tf_{p.id}_preflight"):
        st.session_state[f"tf_{p.id}_preflight_result"] = render.preflight_check(
            str(s.get("comfyui_url", "")), str(s.get("comfyui_workflow_json", "")))
    preflight = st.session_state.get(f"tf_{p.id}_preflight_result")
    if preflight:
        if preflight["passed"]:
            st.success("Required local production checks passed.")
        else:
            st.warning("One or more required production checks failed; local motion fallback remains available.")
        st.dataframe(
            [{"Check": name, "Passed": passed} for name, passed in preflight["checks"].items()],
            hide_index=True, width="stretch",
        )
        st.caption(
            f"GPU: {preflight['gpu']['name'] or 'not detected'} "
            f"({preflight['gpu']['vram_mb'] or 'unknown'} MiB VRAM); "
            f"OpenGL: {'available' if preflight['checks']['opengl'] else 'unavailable'}; "
            f"ComfyUI: {preflight['comfyui_detail']}."
        )
    st.markdown("#### 🎞️ Local scene motion engines")
    st.caption("Procedural graphics run as isolated Remotion scenes, then join the existing Timeline assembly and receive "
               "the usual captions, transitions, audio and export treatment.")
    st.markdown("**Procedural motion-graphic brand palette**")
    brand_cols = st.columns(3)
    brand_values = [
        brand_cols[0].color_picker("Primary", s.get("brand_primary_color", "#8B5CF6"),
                                   key=f"tf_{p.id}_proc_brand_primary"),
        brand_cols[1].color_picker("Secondary", s.get("brand_secondary_color", "#22D3EE"),
                                   key=f"tf_{p.id}_proc_brand_secondary"),
        brand_cols[2].color_picker("Accent", s.get("brand_accent_color", "#F472B6"),
                                   key=f"tf_{p.id}_proc_brand_accent"),
    ]
    brand_keys = ("brand_primary_color", "brand_secondary_color", "brand_accent_color")
    if any(s.get(key) != value for key, value in zip(brand_keys, brand_values)):
        for key, value in zip(brand_keys, brand_values):
            s[key] = value
        p.save()
    st.caption("These project colors and the Channel Name are passed dynamically to every procedural template.")
    engine_col, apply_col = st.columns([3, 1])
    with engine_col:
        default_video_source = setting(
            p, "default_video_source", "select", "Default videoSource for new scenes",
            options=list(VIDEO_SOURCES), format_func=lambda key: VIDEO_SOURCES[key],
        )
        setting(
            p, "ai_video_fallback_source", "select", "Fallback when an AI-video scene cannot run",
            options=["original_motion", "ai_image"],
            format_func=lambda key: {"original_motion": "Local FFmpeg motion", "ai_image": "AI still + motion"}[key],
        )
    with apply_col:
        if st.button("Apply to all scenes", disabled=running or not plan, width="stretch"):
            for scene in plan.scenes:
                scene.video_source = default_video_source
            p.set_plan(plan)
            p.save()
            _flash(f"Applied {VIDEO_SOURCES[default_video_source]} to all scenes")
            st.rerun()
    st.caption("DepthFlow, cutout and Remotion dependencies are optional. If a selected engine is unavailable, the built-in "
               "FFmpeg motion renderer is used and the warning is recorded in Providers.")
    st.markdown("#### 🚀 Produce")
    if not plan:
        st.info("Generate a plan first (✨ Create).")
        return
    b1, b2, b3 = st.columns(3)
    if b1.button("🖼️ Prepare visuals + voices only", width="stretch", disabled=running):
        jobs.MANAGER.start_render(p, assets_only=True)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    if b2.button("🎬 Render final film", type="primary", width="stretch", disabled=running):
        jobs.MANAGER.start_render(p)
        st.session_state[f"tf_was_running_{p.id}"] = True
        st.rerun()
    if b3.button("⏹ Cancel job", width="stretch", disabled=not running):
        jobs.MANAGER.cancel(p.id)
        st.toast("Cancelling…")
    st.caption("Rendering is incremental: finished scenes are reused, and only scenes whose prompts, voice or look "
               "changed are regenerated. Jobs keep running if you switch pages; after an app restart, press Resume.")
    rows = []
    for i, sc in enumerate(plan.scenes):
        x = p.state(sc.id)
        rows.append({"#": i + 1, "Scene": sc.title, "Status": f"{STATUS_ICON.get(x.get('status', 'pending'), '')} "
                     f"{x.get('status', 'pending')}", "Visual": x.get("image_engine") or ("stock" if x.get("stock") else ""),
                     "Length": f"{x['clip_len']:.1f}s" if x.get("clip_len") else "", "Error": (x.get("error") or "")[:120]})
    st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander("Full project log"):
        st.markdown("<div class='tf-log'>" + "<br>".join(_esc(x) for x in reversed(p.data.get("logs", []))) + "</div>",
                    unsafe_allow_html=True)


def page_localize() -> None:
    project = _project()
    if not project or not project.data.get("localization"):
        st.info("Choose a finished project on the Dashboard and create a linked localization variant.")
        return
    localization_data = project.data["localization"]
    source_id = localization_data["source_project_id"]
    target_language = localization_data["target_language"]
    source = jobs.load_project(source_id)
    st.markdown(f"### 🌐 Localize project · {target_language}")
    st.caption(f"Linked child of `{source_id}`. Source visuals, clips, and music are reused; the source project is not edited.")
    if source and source.plan:
        st.caption(f"Source language: {localization_data.get('source_language', 'Unknown')} · "
                   f"{len(source.plan.scenes)} scenes · Visuals and music remain shared.")
    if project.settings.get("youtube_contains_synthetic_media"):
        st.info("The altered/synthetic-content flag defaults ON for this AI-narrated variant. Review it in Render & Export; "
                "this is a reminder, not a compliance determination.")
    stage = localization_data.get("stage", "translation_pending")
    st.markdown(f"**Current step:** {stage.replace('_', ' ').title()}")

    estimate = localization.estimate_work(project)
    with st.expander("1 · Translation and cost estimate", expanded=stage in ("translation_pending", "translation_review")):
        st.caption(
            f"{estimate['scene_translation_calls']} scene translation requests + "
            f"{estimate['metadata_translation_calls']} metadata request · "
            f"about {estimate['estimated_input_characters']:,} source characters."
        )
        route = st.radio(
            "Translation route",
            ["free", "automatic"],
            format_func=lambda value: (
                "Free-only OpenRouter models (network required; no paid fallback)"
                if value == "free" else "Configured automatic provider routing (may be metered)"
            ),
            horizontal=False,
            key=f"tf_{project.id}_localize_route",
            disabled=_running(project),
        )
        translation_paid_ok = False
        if route == "automatic":
            st.warning("Automatic provider routing may use a metered provider.")
            translation_paid_ok = st.checkbox(
                "I explicitly approve using configured providers that may be metered for this translation",
                key=f"tf_{project.id}_localize_translation_paid",
                disabled=_running(project),
            )
        glossary = st.text_area(
            "Do not translate (one brand or character name per line)",
            value="\n".join(localization_data.get("glossary") or []),
            key=f"tf_{project.id}_localize_glossary",
            disabled=_running(project),
            help="Names are also preserved as character and dialogue speaker identifiers.",
        )
        if route == "free":
            st.caption("Estimated provider charge: $0. This route can fail if no free model or provider access is available.")
        else:
            st.caption("No provider price estimate is available; requests will use the configured automatic routing.")
        if stage == "translation_pending" or stage in ("translation_error", "translation_cancelled"):
            if st.button(
                "Create machine-translation draft",
                key=f"tf_{project.id}_localize_translate",
                type="primary",
                disabled=_running(project) or (route == "automatic" and not translation_paid_ok),
            ):
                localization_data["glossary"] = [line.strip() for line in glossary.splitlines() if line.strip()]
                project.save()
                try:
                    started = localization.start_translation_job(
                        project, localization_data["glossary"], route, translation_paid_ok,
                    )
                    if started:
                        st.rerun()
                    st.info("A project job is already running.")
                except Exception as exc:
                    st.error(f"Could not start translation: {exc}")

    draft = localization_data.get("translation_draft")
    if draft and stage in ("translation_review", "translation_approved", "audio_ready", "rendered"):
        st.markdown("#### 2 · Review translation")
        st.warning("Machine-translation draft: review and edit every scene before approving. No speech is generated before approval.")
        if stage == "translation_review":
            edited = json.loads(json.dumps(draft))
            plan = source.plan if source else None
            source_scenes = {scene.id: scene for scene in plan.scenes} if plan else {}
            for scene_id, row in draft.get("scenes", {}).items():
                original = source_scenes.get(scene_id)
                with st.expander(f"Scene {scene_id} · {original.title if original else ''}", expanded=False):
                    left, right = st.columns(2)
                    for field, label in (
                        ("title", "Scene title"), ("chapter", "Chapter"), ("narration", "Narration"),
                        ("overlay_text", "Overlay text"),
                    ):
                        left.text_area(
                            f"Source {label}",
                            value=getattr(original, field, "") if original else "",
                            key=f"tf_{project.id}_source_{scene_id}_{field}",
                            disabled=True,
                            height=90 if field == "narration" else 60,
                        )
                        widget_key = f"tf_{project.id}_draft_{scene_id}_{field}"
                        current_value = st.session_state.get(widget_key, row.get(field, ""))
                        edited["scenes"][scene_id][field] = right.text_area(
                            f"Draft {label}", value=current_value, key=widget_key,
                            height=90 if field == "narration" else 60,
                        )
                    source_dialogue = original.dialogue if original else []
                    for index, translated_line in enumerate(row.get("dialogue") or []):
                        source_line = source_dialogue[index].line if index < len(source_dialogue) else ""
                        speaker = translated_line.get("speaker", "")
                        left.text_area(
                            f"Source dialogue · {speaker}",
                            value=source_line, key=f"tf_{project.id}_source_{scene_id}_dialogue_{index}",
                            disabled=True, height=60,
                        )
                        widget_key = f"tf_{project.id}_draft_{scene_id}_dialogue_{index}"
                        current_value = st.session_state.get(widget_key, translated_line.get("line", ""))
                        edited["scenes"][scene_id]["dialogue"][index]["line"] = right.text_area(
                            f"Draft dialogue · {speaker}", value=current_value, key=widget_key, height=60,
                        )
            st.markdown("##### YouTube metadata")
            source_meta = {
                "title": source.plan.title if source and source.plan else "",
                "youtube_title": source.plan.youtube_title if source and source.plan else "",
                "youtube_description": source.plan.youtube_description if source and source.plan else "",
            }
            metadata_col1, metadata_col2 = st.columns(2)
            for field, label in (
                ("title", "Project title"), ("youtube_title", "YouTube title"),
                ("youtube_description", "YouTube description"),
            ):
                metadata_col1.text_area(
                    f"Source {label}", value=source_meta[field],
                    key=f"tf_{project.id}_source_metadata_{field}", disabled=True,
                    height=100 if field == "youtube_description" else 60,
                )
                widget_key = f"tf_{project.id}_draft_metadata_{field}"
                current_value = st.session_state.get(widget_key, draft["metadata"].get(field, ""))
                edited["metadata"][field] = metadata_col2.text_area(
                    f"Draft {label}", value=current_value, key=widget_key,
                    height=100 if field == "youtube_description" else 60,
                )
            metadata_col1.text_area(
                "Source tags", value=", ".join(source.plan.tags) if source and source.plan else "",
                key=f"tf_{project.id}_source_metadata_tags", disabled=True,
            )
            tags_key = f"tf_{project.id}_draft_metadata_tags"
            tags_value = st.session_state.get(tags_key, ", ".join(draft["metadata"].get("tags") or []))
            edited["metadata"]["tags"] = [tag.strip() for tag in st.text_area(
                "Draft tags (comma separated)", value=tags_value, key=tags_key,
            ).split(",") if tag.strip()]
            edit_col1, edit_col2 = st.columns(2)
            if edit_col1.button("Save translation edits", key=f"tf_{project.id}_localize_save_draft"):
                localization_data["translation_draft"] = edited
                localization_data["glossary"] = draft.get("glossary", [])
                project.save()
                st.success("Translation edits saved. Synthesis remains locked until approval.")
                st.rerun()
            if edit_col2.button(
                "Approve translation and unlock speech",
                key=f"tf_{project.id}_localize_approve",
                type="primary",
                disabled=_running(project),
            ):
                try:
                    localization.approve_translation(project, edited)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not approve translation: {exc}")
        else:
            st.success("Translation approved. Review the localized plan in Storyboard if you want to make further edits.")

    localization_data = project.data.get("localization") or {}
    if localization_data.get("stage") in ("translation_approved", "audio_ready", "rendered"):
        st.markdown("#### 3 · Choose target-language voices")
        language = str(localization_data["target_language"])
        settings_before = json.dumps(project.settings, sort_keys=True, default=str)
        engine_options = ["edge"]
        if language == "English":
            engine_options.extend(["kokoro", "groq_orpheus"])
        if language in tts.SARVAM_VOICES:
            engine_options.append("sarvam")
        if config.secret("QWEN3_TTS_URL"):
            engine_options.append("qwen3_tts")
        if config.secret("DIA_TTS_URL"):
            engine_options.append("dia")
        engine_options = list(dict.fromkeys(engine_options))
        current_engine = project.settings.get("voice_engine", "edge")
        if current_engine not in engine_options:
            current_engine = "edge"
            project.settings["voice_engine"] = current_engine
        engine = st.selectbox(
            "Narration and dialogue engine", engine_options,
            index=engine_options.index(current_engine),
            format_func=lambda value: tts.TTS_ENGINES[value],
            key=f"tf_{project.id}_localize_engine",
            disabled=_running(project) or localization_data.get("stage") != "translation_approved",
        )
        if engine != project.settings.get("voice_engine"):
            project.settings["voice_engine"] = engine
        voice_choices = tts.voice_options(language, engine)
        if not voice_choices:
            st.error(f"{engine} has no configured voices for {language}. Choose a supported engine.")
        elif engine == "edge":
            st.warning("Edge TTS is online and draft-only. Review voice output before using it.")
        elif engine == "kokoro":
            st.caption("Kokoro synthesis runs locally for English.")
        elif engine in ("qwen3_tts", "dia"):
            st.caption("This configured local bridge is used; no hosted endpoint or voice cloning is used.")
        elif engine in ("sarvam", "groq_orpheus"):
            st.warning("This hosted voice provider may be metered or quota-limited.")
        provider_configured = True
        if engine == "sarvam" and not config.sarvam_key():
            st.warning("SARVAM_API_KEY is not configured for this project.")
            provider_configured = False
        if engine == "groq_orpheus" and not config.groq_key():
            st.warning("GROQ_API_KEY is not configured for this project.")
            provider_configured = False

        voice_ids = [voice_id for voice_id, _ in voice_choices]
        labels = dict(voice_choices)
        current_voice = project.settings.get("voice", "")
        if voice_ids:
            if current_voice not in voice_ids:
                current_voice = voice_ids[0]
            project.settings["voice"] = st.selectbox(
                "Narrator voice", voice_ids, index=voice_ids.index(current_voice),
                format_func=lambda voice_id: labels.get(voice_id, voice_id),
                key=f"tf_{project.id}_localize_narrator_voice",
                disabled=_running(project) or localization_data.get("stage") != "translation_approved",
            )
            project.settings["dialogue_voices"] = True
            if project.plan and project.plan.characters:
                st.caption("Character voices are mapped to voices available in the selected target language.")
                character_voices = project.settings.setdefault("character_voices", {})
                for character in project.plan.characters:
                    existing = character_voices.get(character.name, current_voice)
                    if existing not in voice_ids:
                        existing = current_voice
                    character_voices[character.name] = st.selectbox(
                        f"{character.name} · dialogue voice", voice_ids,
                        index=voice_ids.index(existing),
                        format_func=lambda voice_id: labels.get(voice_id, voice_id),
                        key=f"tf_{project.id}_localize_character_{character.name}",
                        disabled=_running(project) or localization_data.get("stage") != "translation_approved",
                    )
        paid_voice_ok = False
        edge_draft_ok = False
        if engine in ("sarvam", "groq_orpheus"):
            paid_voice_ok = st.checkbox(
                "I explicitly approve hosted speech synthesis, which may be metered",
                key=f"tf_{project.id}_localize_voice_paid",
                disabled=_running(project),
            )
        if engine == "edge":
            edge_draft_ok = st.checkbox(
                "I approve online Edge TTS draft synthesis",
                key=f"tf_{project.id}_localize_edge_approval",
                disabled=_running(project),
            )
        plan = project.plan
        speech_text = [
            text for scene in (plan.scenes if plan else [])
            for text in [scene.narration] + [line.line for line in scene.dialogue]
        ]
        speech_chars = sum(len(text) for text in speech_text)
        voice_requests = sum(bool(text.strip()) for text in speech_text)
        st.caption(f"Speech estimate: {voice_requests} scene/dialogue voice parts · {speech_chars:,} characters. "
                   "Cached voice parts are reused; provider pricing and remaining quota vary.")
        if project.settings.get("voice_engine") != engine:
            project.settings["voice_engine"] = engine
        if json.dumps(project.settings, sort_keys=True, default=str) != settings_before:
            project.save()
        can_generate = (
            stage == "translation_approved" and bool(voice_ids) and provider_configured and not _running(project)
            and (engine not in ("sarvam", "groq_orpheus") or paid_voice_ok)
            and (engine != "edge" or edge_draft_ok)
        )
        if st.button(
            "Generate localized speech, alignment, and subtitles",
            key=f"tf_{project.id}_localize_audio",
            type="primary",
            disabled=not can_generate,
        ):
            localization_data["paid_generation_approved"] = paid_voice_ok
            localization_data["edge_draft_approved"] = edge_draft_ok
            project.settings["localization_allow_edge_draft"] = edge_draft_ok
            project.data["localization"] = localization_data
            project.save()
            if jobs.MANAGER.start_task(project, "localized_audio", localization.generate_localized_audio):
                st.rerun()
            st.info("A project job is already running.")

        if localization_data.get("stage") in ("audio_ready", "rendered"):
            for warning in localization_data.get("qa_warnings") or []:
                st.warning(warning)
            srt_path = localization_data.get("srt")
            vtt_path = localization_data.get("vtt")
            download_cols = st.columns(2)
            for col, label, path in (
                (download_cols[0], "Download localized SRT", srt_path),
                (download_cols[1], "Download localized VTT", vtt_path),
            ):
                if path and Path(path).is_file():
                    col.download_button(
                        label, Path(path).read_bytes(), file_name=Path(path).name,
                        mime="text/plain", key=f"tf_{project.id}_{label.replace(' ', '_')}",
                    )
            for key, label in (("source_srt", "Source-language SRT"), ("source_vtt", "Source-language VTT")):
                path = (project.data.get("outputs") or {}).get(key)
                if path and Path(path).is_file():
                    st.download_button(
                        f"Download {label}", Path(path).read_bytes(), file_name=Path(path).name,
                        mime="text/plain", key=f"tf_{project.id}_{key}",
                    )
            if localization_data.get("stage") == "audio_ready":
                st.info("Audio and local word alignment are ready. The translation, voices, and new timing will be used for render.")
                if st.button(
                    "Render localized project", key=f"tf_{project.id}_localize_render",
                    type="primary", disabled=_running(project),
                ):
                    if jobs.MANAGER.start_render(project):
                        st.rerun()
                    st.info("A project job is already running.")
            if localization_data.get("stage") == "rendered":
                video_path = localization_data.get("rendered_video")
                if video_path and Path(video_path).is_file():
                    st.video(video_path)
                if st.button("Build project ZIP", key=f"tf_{project.id}_localize_zip"):
                    try:
                        package = jobs.package_zip(project)
                        st.session_state[f"tf_{project.id}_localize_package"] = str(package)
                    except Exception as exc:
                        st.error(f"Could not build project ZIP: {exc}")
                package_path = st.session_state.get(f"tf_{project.id}_localize_package")
                if package_path and Path(package_path).is_file():
                    st.download_button(
                        "Download localized project ZIP", Path(package_path).read_bytes(),
                        file_name=Path(package_path).name, mime="application/zip",
                        key=f"tf_{project.id}_localize_zip_download",
                    )


def page_providers() -> None:
    conf = config.configured_providers()
    breakers = http.breaker_status()
    usage = cache.usage_today()
    st.markdown("#### 🔌 Providers")
    rows = []
    roles = {"groq": "Groq LLM + Orpheus TTS (TTS app cap: 10 RPM / 100 requests per UTC day)",
             "sarvam": "Optional Hindi / Hinglish Bulbul v4 Flash TTS",
             "openrouter": "Free :free LLM models with rate-limit rotation",
             "cloudflare": "FLUX.1 Schnell bulk stills; FLUX.2 Klein reserved for Visual Bible / opt-in images",
             "pixabay": "Free stock video & photos", "pexels": "Stock video & photos (200 req/hr, 20k/month)",
             "gemini": "Gemini 3.5 Flash-Lite (local cap 500/day) + 3.8 Flash (20/day)",
             "pollinations": "Authenticated image endpoint; explicit API-key use may consume account balance"}
    for k, ok in conf.items():
        blocked = [f"{b}: {r[:90]}" for b, r in breakers.items() if b.split(":")[0].startswith(k.split(" ")[0])]
        rows.append({"Provider": k, "Key": "✅ configured" if ok else "— missing", "Role": roles.get(k, ""),
                     "Status": ("⏸ " + " | ".join(blocked)) if blocked else ("ready" if ok else "")})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Keys are read from `.env` / environment on the server and never sent to the browser. Free-provider "
               "limits are tracked locally; rate limits are not bypassed.")
    st.caption("Groq's current model catalog lists per-token prices. Groq calls may be metered depending on your account plan; "
               "the local TTS request cap is not a billing guarantee.")
    st.markdown("[Photos and videos provided by Pexels](https://www.pexels.com)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated Neurons (local calculation; resets 00:00 UTC)",
              f"{usage.get('cloudflare_neurons', 0):.0f}",
              f"of {cache.CLOUDFLARE_FREE_NEURONS} free", delta_color="off")
    c2.metric("OpenRouter spend today", f"${usage.get('openrouter_usd', 0):.2f}")
    c3.metric("API calls today", sum((usage.get("calls") or {}).values()))
    st.caption(f"Groq Orpheus TTS requests today: {usage.get('calls', {}).get('groq_tts', 0)} / 100. "
               "The local request limiter allows at most 10 per minute.")
    gemini_calls = usage.get("calls", {})
    st.caption("Gemini local daily caps: "
               f"Flash-Lite {gemini_calls.get('gemini:gemini-3.5-flash-lite', 0)} / 500; "
               f"Flash creative {gemini_calls.get('gemini:gemini-3.8-flash', 0)} / 20.")
    pexels_quota = cache.provider_quota("pexels")
    remote_remaining = pexels_quota.get("remote_month_remaining")
    pexels_month = (f"{remote_remaining} requests remain this month (provider-reported)" if remote_remaining is not None
                    else f"{pexels_quota['monthly_used']} locally tracked requests this month")
    st.caption(f"Pexels: {pexels_quota['hourly_used']} / 200 requests in the rolling hour; {pexels_month}. "
               f"Today: {gemini_calls.get('pexels', 0)} requests.")
    if usage.get("calls"):
        st.caption(" · ".join(f"{k}: {v}" for k, v in sorted(usage["calls"].items())))
    if config.pollinations_key_kind() == "publishable":
        st.warning("POLLINATIONS_API_KEY has a pk_ publishable prefix. Image requests require a secret sk_ key and will return HTTP 401.")
    if config.pollinations_key_kind() == "unknown" and config.pollinations_key():
        st.warning("Pollinations key prefix is not recognized. Authenticated image requests require an sk_ secret key.")
    provider_project = _project()
    comfy_url = (
        str(provider_project.settings.get("comfyui_url") or config.comfyui_url())
        if provider_project else config.comfyui_url()
    )
    workflow_path = config.comfyui_workflow_path()
    st.markdown("#### 🧩 Optional local ComfyUI")
    st.caption(f"Configured endpoint: {comfy_url or 'invalid URL'} · workflow: "
               f"{workflow_path or 'not configured'}. When ComfyUI is not used or unavailable, use the built-in "
               "DepthFlow CPU/GPU and FFmpeg motion fallback chain.")
    if provider_project:
        remote_opt_in = setting(
            provider_project, "comfyui_remote", "toggle",
            "Explicitly enable remote ComfyUI (only after reviewing its cost and privacy)",
            help="Remote requests are blocked unless this is checked. The $0 notebook label is an operator estimate, not a cost guarantee.",
        )
        endpoint = st.text_input(
            "ComfyUI endpoint URL", value=comfy_url,
            key=f"tf_{provider_project.id}_comfyui_endpoint",
            help="Use a loopback URL for local ComfyUI. Remote Quick Tunnels must be HTTPS trycloudflare.com URLs.",
        )
        if st.button("Save and validate ComfyUI endpoint", key="tf_comfy_save_endpoint"):
            try:
                parsed_endpoint = comfyui_bridge.validate_endpoint(endpoint, remote_opt_in)
                host = urlparse(parsed_endpoint).hostname or ""
                if host not in ("localhost", "127.0.0.1", "::1"):
                    parsed_endpoint = comfyui_bridge.validate_quick_tunnel_url(parsed_endpoint, remote_opt_in)
                provider_project.settings["comfyui_url"] = parsed_endpoint
                provider_project.save()
                st.success("ComfyUI endpoint saved. No generation request was submitted.")
                comfy_url = parsed_endpoint
            except ValueError as exc:
                st.error(str(exc))
        uploaded_workflow = st.file_uploader(
            "Exported ComfyUI identity/image workflow (.json)", type=["json"],
            key=f"tf_{provider_project.id}_comfy_identity_workflow",
        )
        if uploaded_workflow is not None and st.button(
            "Save identity workflow", key=f"tf_{provider_project.id}_comfy_save_identity_workflow",
        ):
            try:
                if uploaded_workflow.size > 2 * 1024 * 1024:
                    raise ValueError("Workflow JSON must be 2 MiB or smaller.")
                workflow_data = json.loads(uploaded_workflow.getvalue().decode("utf-8"))
                if not isinstance(workflow_data, dict) or not workflow_data:
                    raise ValueError("Workflow JSON must contain a non-empty exported workflow object.")
                workflow_dir = provider_project.dir / "comfy_workflows"
                workflow_dir.mkdir(parents=True, exist_ok=True)
                workflow_target = workflow_dir / "identity_workflow.json"
                temporary_workflow = workflow_target.with_name(workflow_target.name + ".tmp")
                temporary_workflow.write_text(json.dumps(workflow_data), encoding="utf-8")
                temporary_workflow.replace(workflow_target)
                provider_project.settings["comfyui_image_workflow_json"] = str(workflow_target)
                provider_project.save()
                st.success("Identity workflow saved locally. Custom nodes and model weights are not installed automatically.")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                st.error(f"Could not save ComfyUI workflow: {exc}")
        image_presets = comfyui_bridge.preset_labels("image")
        catalog_status = comfyui_bridge.validate_preset_catalog()
        if catalog_status["status"] == "ready":
            st.caption(
                f"Preset catalog: {catalog_status['presets']} definitions validated locally. "
                "Active server node/model compatibility is checked only when requested below."
            )
        else:
            st.warning("Preset catalog validation issues: " + "; ".join(catalog_status["issues"]))
        parsed_comfy = urlparse(comfy_url) if comfy_url else None
        is_local_endpoint = bool(
            parsed_comfy and parsed_comfy.hostname in ("localhost", "127.0.0.1", "::1")
        )
        if is_local_endpoint:
            capability_cache_key = f"tf_{provider_project.id}_local_comfy_capabilities"
            cached_capability = st.session_state.get(capability_cache_key) or {}
            if (cached_capability.get("url") != comfy_url
                    or time.time() - float(cached_capability.get("checked_at", 0)) > 60):
                try:
                    workflow_value = str(provider_project.settings.get("comfyui_image_workflow_json", ""))
                    workflow_file = Path(workflow_value) if workflow_value and Path(workflow_value).is_file() else None
                    report = comfyui_bridge.discover_preset_capabilities(
                        comfy_url, workflow_file,
                        allow_remote=False, timeout=2,
                    )
                    cached_capability = {
                        "url": comfy_url, "checked_at": time.time(), "report": report, "error": "",
                    }
                except (OSError, RuntimeError, ValueError) as exc:
                    cached_capability = {
                        "url": comfy_url, "checked_at": time.time(), "report": {}, "error": str(exc),
                    }
                st.session_state[capability_cache_key] = cached_capability
            if cached_capability.get("report"):
                st.caption("Local ComfyUI capabilities were checked on Providers page load.")
                st.dataframe([
                    {
                        "Preset": result["label"],
                        "Runnable with loaded workflow": result["runnable"],
                        "Missing server nodes": ", ".join(result["missing_nodes"]),
                        "Stale model choices": "; ".join(result["stale_models"]),
                    }
                    for result in cached_capability["report"].values()
                ], hide_index=True, width="stretch")
            elif cached_capability.get("error"):
                st.caption("Local ComfyUI capability probe unavailable; built-in rendering is unaffected. "
                           + cached_capability["error"])
        if image_presets:
            setting(
                provider_project, "comfyui_image_preset", "select", "Identity / image workflow preset",
                options=list(image_presets),
                format_func=lambda value: image_presets[value],
            )
        if st.button(
            "Inspect active ComfyUI nodes and model choices",
            key=f"tf_{provider_project.id}_comfy_capabilities",
            disabled=not comfy_url,
            help="Makes an explicit request to /object_info; remote endpoints still require the opt-in above.",
        ):
            try:
                selected_preset = str(provider_project.settings.get("comfyui_image_preset", ""))
                candidate_workflow = str(provider_project.settings.get("comfyui_image_workflow_json", ""))
                workflow_file = (
                    Path(candidate_workflow)
                    if candidate_workflow and Path(candidate_workflow).is_file() else None
                )
                capabilities = comfyui_bridge.discover_preset_capabilities(
                    comfy_url, workflow_file,
                    allow_remote=remote_opt_in,
                )
                st.dataframe([
                    {
                        "Preset": result["label"],
                        "Runnable with loaded workflow": result["runnable"],
                        "Missing server nodes": ", ".join(result["missing_nodes"]),
                        "Missing workflow nodes": ", ".join(result["missing_workflow_nodes"]),
                        "Stale model choices": "; ".join(result["stale_models"]),
                        "Model weights": ", ".join(result["model_requirements"]),
                    }
                    for result in capabilities.values()
                ], hide_index=True, width="stretch")
                capability = capabilities.get(selected_preset, {})
                if capability.get("runnable"):
                    st.success("Selected workflow nodes and model choices are compatible with this server.")
                else:
                    st.warning("Preset is not currently runnable. Review missing nodes, stale choices, and manual model requirements above.")
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"ComfyUI capability inspection failed: {exc}")
        notebook_bytes = json.dumps(
            comfyui_bridge.cloud_gpu_worker_notebook(), indent=2, ensure_ascii=False,
        ).encode("utf-8")
        st.download_button(
            "⬇️ Download Free Cloud GPU Worker notebook (.ipynb)",
            notebook_bytes,
            file_name="tubeforge-free-comfyui-worker.ipynb",
            mime="application/x-ipynb+json",
            key=f"tf_{provider_project.id}_download_gpu_worker",
            help="Notebook starts ComfyUI and Cloudflare Quick Tunnel; it does not fetch model weights or submit generation jobs.",
        )
    if st.button("Check ComfyUI connection", key="tf_comfy_check"):
        try:
            remote_opt_in = bool(provider_project and provider_project.settings.get("comfyui_remote", False))
            endpoint = comfyui_bridge.validate_endpoint(comfy_url, remote_opt_in)
            response = http.request("comfyui", "GET", f"{endpoint}/system_stats", timeout=4, retries=0)
            st.success(f"ComfyUI responded (HTTP {response.status_code}).")
        except (OSError, RuntimeError, ValueError) as exc:
            st.warning(f"ComfyUI unavailable; local DepthFlow / FFmpeg remains available: {exc}")
    st.markdown("#### 🧠 Optional local neural finish tools")
    neural_status = render.neural_finish_status()
    st.dataframe([
        {"Tool": label, "Status": "Available" if status["available"] else "Not installed",
         "Details": status.get("path") or status.get("detail", "")}
        for label, status in (
            ("RIFE frame interpolation", neural_status["rife"]),
            ("Real-ESRGAN upscaling", neural_status["realesrgan"]),
            ("CodeFormer face restoration", neural_status["codeformer"]),
        )
    ], hide_index=True, width="stretch")
    st.caption("Optional weights and binaries are never downloaded by TubeForge. Install them yourself from sources you trust.")
    st.markdown("#### 🎞️ Local motion engines")
    motion_status = render.motion_engine_status()
    engine_labels = {
        "depthflow_3d": "DepthFlow 3D",
        "cutout_2d": "2D layered cutout",
        "procedural_3d_2d": "Remotion procedural 3D/2D",
    }
    st.dataframe([
        {"Engine": engine_labels[key], "Dependencies installed": value["installed"],
         "Last result": value["state"]}
        for key, value in motion_status.items()
    ], hide_index=True, width="stretch")
    depth_tier = motion_status["depthflow_3d"].get("active_tier", "tier_3_ffmpeg_2d_zoom")
    tier_labels = {
        "tier_1_native_depthflow": "Tier 1 Native OpenGL",
        "tier_2_cpu_onnx_depth_parallax": "Tier 2 CPU ONNX 3D",
        "tier_3_ffmpeg_2d_zoom": "Tier 3 FFmpeg 2D",
    }
    st.info("Active DepthFlow tier: " + tier_labels.get(depth_tier, str(depth_tier)))
    for key, value in motion_status.items():
        if value.get("warning"):
            st.warning(f"{engine_labels[key]} fallback: {value['warning']}")
    st.caption("Optional installs: `pip install -r requirements-visual-engines.txt` for DepthFlow/cutout; install Node.js "
               "20+ and run `npm install` in `remotion-engine` for procedural graphics. DepthFlow is distributed under "
               "AGPL-3.0; review its license before enabling it in a redistributed deployment.")
    st.markdown("#### 🧪 Connection tests")
    t1, t2, t3 = st.columns(3)
    if t1.button("Test LLM router", width="stretch"):
        with st.spinner("Asking the AI…"):
            try:
                data, model = llm.complete_json("Reply with JSON only.", 'Return {"ok": true, "film": "<a 3 word film title>"}',
                                                task="fast", max_tokens=200, use_cache=False)
                st.success(f"{model}: {data}")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))
    if t2.button("Test OpenRouter credits", width="stretch"):
        try:
            st.json(video.openrouter_credits() or {"error": "no key"})
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    if t3.button("Clear paused providers", width="stretch"):
        with http._breaker_lock:
            http._breaker.clear()
        _flash("Providers will be retried on the next request")
        st.rerun()
    st.markdown("#### 🧪 Minimal-quota live provider verification")
    st.caption("Runs one small real request for each configured provider. Requests may consume the provider's quota; "
               "unset providers are reported as SKIPPED. Raw keys are never printed.")
    if st.button("Run Live Key Check (Minimal Quota)", key="tf_live_provider_check"):
        script = Path(__file__).resolve().parents[1] / "scripts" / "test_live_providers.py"
        with st.spinner("Running minimal live checks; this may take a few minutes…"):
            try:
                proc = subprocess.run([sys.executable, str(script), "--json"], capture_output=True,
                                      text=True, timeout=600, check=False)
                report = json.loads(proc.stdout)
                st.dataframe(report.get("results", []), hide_index=True, width="stretch")
                st.json(report.get("summary", {}))
                if proc.stderr.strip():
                    st.caption(proc.stderr[-1200:])
            except subprocess.TimeoutExpired:
                st.error("Live provider checks timed out. No secret values were collected.")
            except (json.JSONDecodeError, OSError) as exc:
                st.error(f"Could not read live provider results: {exc}")
    st.markdown("#### 🔐 YouTube OAuth (private drafts only)")
    client_path = Path(config.youtube_client_secret_path())
    client_upload = st.file_uploader("Add OAuth client_secret.json", type=["json"], key="tf_youtube_client_secret")
    if client_upload is not None and st.button("Save OAuth client file", key="tf_save_youtube_client"):
        try:
            payload = json.loads(client_upload.getvalue().decode("utf-8"))
            if not isinstance(payload, dict) or not any(key in payload for key in ("installed", "web")):
                raise ValueError("This does not look like a Google OAuth desktop/web client file.")
            client_path.parent.mkdir(parents=True, exist_ok=True)
            client_path.write_text(json.dumps(payload), encoding="utf-8")
            st.success(f"OAuth client stored locally at {client_path}.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not save OAuth client file: {exc}")
    if client_path.is_file():
        st.caption("OAuth client file is present on this machine; authorization is local and never uploaded to TubeForge.")
        if st.button("Connect / verify YouTube channel (read-only)", key="tf_youtube_connect"):
            try:
                channel = youtube_upload.channel_title(client_path, config.CACHE_DIR / "youtube" / "readonly_token.json",
                                                      allow_browser=True)
                st.success(f"Connected channel: {channel}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"YouTube connection failed: {exc}")
        if st.button("Authorize private draft uploads", key="tf_youtube_upload_auth"):
            try:
                youtube_upload.connect(client_path, config.CACHE_DIR / "youtube" / "token.json",
                                       allow_browser=True)
                st.success("Private draft upload permissions were authorized and saved locally.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"YouTube upload authorization failed: {exc}")
    st.markdown("#### 🖥️ Local engines")
    if st.button("Check Local Engines", width="stretch"):
        script = Path(__file__).resolve().parents[1] / "scripts" / "check_media_env.py"
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.stdout.strip():
                report = json.loads(proc.stdout)
                st.json(report)
                if proc.returncode != 0:
                    st.warning("One or more required local engines are missing or below the supported version.")
            else:
                st.error(proc.stderr.strip() or "Local engine check returned no result.")
        except subprocess.TimeoutExpired:
            st.error("Local engine check timed out.")
        except json.JSONDecodeError:
            st.error(proc.stdout.strip() or proc.stderr.strip() or "Local engine check returned invalid output.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not run the local engine check: {exc}")
    st.markdown("#### Available image engines")
    st.dataframe([{"Engine": e.label, "Tier": e.tier, "Refs": "✅" if e.refs else "", "Ready": "✅" if images.engine_available(k)[0]
                   else "— " + images.engine_available(k)[1][:80], "Note": e.note} for k, e in images.ENGINES.items()
                  if k in images.FREE_ENGINE_KEYS],
                 hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------------------ main
def render_studio(public_mode: bool = False) -> None:
    config.ensure_env_loaded()
    st.markdown(CSS, unsafe_allow_html=True)
    p = _project()
    with st.sidebar:
        st.markdown("### 🎬 Cinematic Studio")
        projects = jobs.list_projects()
        ids = [""] + [x["id"] for x in projects]
        names = {x["id"]: x["title"][:40] or x["id"] for x in projects}
        cur = _pid() if _pid() in ids else ""
        sel = st.selectbox("Project", ids, index=ids.index(cur), format_func=lambda k: names.get(k, "➕ New project"))
        if sel != cur:
            st.session_state["tf_pid"] = sel or None
            st.rerun()
        if p:
            plan = p.plan
            st.caption(f"{len(plan.scenes) if plan else 0} scenes · {p.settings['style']} · {p.settings['resolution']}")
            busy = [x["title"] for x in projects if jobs.MANAGER.is_running(x["id"])]
            if busy:
                st.caption("⚙️ Running: " + ", ".join(b[:24] for b in busy))
        if st.button("↻ Refresh projects and page", width="stretch"):
            st.rerun()
        st.caption("Generation uses configured providers and local tools. Groq and explicit authenticated Pollinations usage may be metered by your account.")
    st.markdown("<div class='tf-hero'><h1>TubeForge Cinematic AI Studio</h1><p>Idea → story → characters → scenes → "
                "visuals → voice → music → edit → render → export. Hollywood-style camera moves, colour grading, "
                "atmosphere, sound design and subtitles.</p></div>", unsafe_allow_html=True)
    _stepper(p)
    _show_flash()
    if p:
        _live_panel(p.id)
    if "tf_nav_next" in st.session_state:
        st.session_state["tf_nav"] = st.session_state.pop("tf_nav_next")
    if st.session_state.get("tf_nav") not in PAGES:
        st.session_state["tf_nav"] = PAGES[1] if not p else PAGES[3]
    nav = st.segmented_control("Navigate", PAGES, key="tf_nav", label_visibility="collapsed")
    nav = nav or (PAGES[1] if not p else PAGES[3])
    {
        PAGES[0]: page_dashboard, PAGES[1]: page_create, PAGES[2]: page_story, PAGES[3]: page_storyboard,
        PAGES[4]: page_timeline, PAGES[5]: page_audio, PAGES[6]: page_render,
        PAGES[7]: page_localize, PAGES[8]: page_providers,
    }[nav]()
