from collections import Counter
from base64 import b64encode
import json
from os import environ
from pathlib import Path

import streamlit as st

from web.camera_server import new_session
from web.coaching import ISSUES, predict_depth, predict_side_windows
from web.pushups import VIEW_LABELS

ROOT = Path(__file__).resolve().parent
VIEWS = {"Front": 2, "Side": 1}
VIEW_HELP = {
    "Front": "Place the camera at your head end. Keep both arms visible.",
    "Side": "Show your whole body from the side, from nose to ankles.",
}
DEPTH_LABELS = {"full_depth": "Full depth", "shallow_depth": "Shallow"}
SIDE_LABELS = {"ok": "Good form", "hips_high": "Hips too high", "chest_high": "Chest too high"}


def audio_script():
                                                                                                  
    clips = {path.stem: b64encode(path.read_bytes()).decode("ascii")
             for path in (ROOT / "static/audio").glob("*.mp3")}
    return f"const recordedClips = {json.dumps(clips)};\n" + (ROOT / "audio.js").read_text(encoding="utf-8")


audio_panel = st.components.v2.component(
    "pushup_audio",
    html='<button type="button" aria-pressed="false">Enable sound</button>',
    css="""button{background:#252d28;border:1px solid #3c493f;border-radius:8px;
    color:#f2f5f3;padding:10px 15px;min-height:42px;font:600 14px system-ui;cursor:pointer}
    button[aria-pressed="true"]{border-color:#c6ff3d;color:#c6ff3d}
    button:focus-visible{outline:2px solid #c6ff3d;outline-offset:3px}""",
    js=audio_script(),
)

camera_panel = st.components.v2.component(
    "coach_camera",
    html="""
      <div class="screen" hidden>
        <video playsinline muted aria-label="Live camera preview"></video>
        <canvas aria-hidden="true"></canvas>
        <span class="overlay-count" aria-hidden="true" hidden></span>
        <span class="overlay-cue" aria-hidden="true" hidden></span>
      </div>
      <div class="controls">
        <label>Camera lens <select><option value="environment">Rear</option><option value="user">Front</option></select></label>
        <button class="camera" type="button">Enable camera</button>
        <button class="voice" type="button" aria-pressed="false" disabled>Enable voice commands</button>
      </div>
      <p class="status" role="status">Camera off.</p><p class="mic-status" role="status"></p>
    """,
    css="""
      .screen {position:relative;background:#0a0d0b;border-radius:10px;overflow:hidden;
               height:auto;aspect-ratio:4/3;max-height:57vh}
      video,canvas {position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
      canvas,.overlay-count,.overlay-cue {pointer-events:none}
      .overlay-count,.overlay-cue {position:absolute;background:#121613e8;color:#c6ff3d;
                                   border-radius:8px;padding:5px 12px;font:800 1.1rem system-ui}
      .overlay-count {top:10px;left:10px;font-size:clamp(2rem,8vw,4rem);line-height:1.05}
      .overlay-cue {bottom:10px;left:50%;transform:translateX(-50%);text-align:center;white-space:nowrap}
      [hidden] {display:none}
      .controls {display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:8px}
      label {display:flex;align-items:center;gap:6px;font: 500 13px system-ui}
      button,select {background:#252d28;border:1px solid #3c493f;border-radius:8px;color:#f2f5f3;
                     padding:8px 12px;min-height:42px;font:600 14px system-ui}
      button:not(:disabled) {cursor:pointer}
      button:disabled {opacity:.5}
      button[aria-pressed="true"] {border-color:#c6ff3d;color:#c6ff3d}
      button:focus-visible,select:focus-visible {outline:2px solid #c6ff3d;outline-offset:2px}
      p {color:#b8c6bb;font: 400 13px system-ui;margin:7px 0 0}
      p:empty {display:none}
    """,
    js=(ROOT / "camera.js").read_text(encoding="utf-8"),
)


def score_band(score):
    if score is None:
        return "unknown"
    if score >= 80:
        return "good"
    return "fair" if score >= 50 else "low"


def rep_strip(repetitions, depth):
    if not repetitions:
        st.html('<p class="pc-empty">Your completed reps will appear here.</p>')
        return
    bars = []
    for index, rep in enumerate(repetitions):
        band = score_band(rep.score)
        score = str(rep.score) if rep.score is not None else "Unscored"
        title = f"Rep {index + 1}: {score}"
        if rep.issue:
            title += f" · {ISSUES[rep.issue]}"
        if index in depth:
            title += f" · {DEPTH_LABELS[depth[index]]}"
        height = max(8, rep.score or 0)
        bars.append(f'<div class="pc-bar-group" title="{title}" aria-label="{title}" role="img">'
                    f'<span class="pc-bar pc-bar--{band}" style="--score:{height}%"></span>'
                    f'<span class="pc-bar-label">{index + 1}</span></div>')
    st.html(f'<div class="pc-chart-scroll" tabindex="0" aria-label="Rep scores from 0 to 100">'
            f'<div class="pc-chart">{"".join(bars)}</div></div>'
            '<div class="pc-legend"><span class="pc-good">80–100</span><span class="pc-fair">50–79</span>'
            '<span class="pc-low">0–49</span><span class="pc-unknown">Unscored</span></div>')


def summary(state, depth, failed):
    scored = [(i, r) for i, r in enumerate(state.repetitions) if r.score is not None]
    best = max(scored, key=lambda item: item[1].score) if scored else None
    average = f"{round(sum(r.score for _, r in scored) / len(scored))}/100" if scored else "—"
    best_label = f"#{best[0] + 1} · {best[1].score}/100" if best else "—"
    issues = Counter(r.issue for _, r in scored if r.issue)
    focus = ISSUES[issues.most_common(1)[0][0]] if issues else "None detected" if scored else "—"
    items = (("Reps", state.count), ("Avg. form", average), ("Best rep", best_label), ("Main issue", focus))
    metrics = "".join(f"<div><small>{label}</small><strong>{value}</strong></div>" for label, value in items)
    scoring = "Side model · percentage of frames with good form" if state.view == 1 else "Front view · geometric score"
    st.html(f'<h2 class="pc-heading">Set summary</h2><div class="pc-summary">{metrics}</div>'
            f'<p class="pc-caption">{scoring} · {len(scored)} of {state.count} reps scored</p>')
    if state.view == 1:
        forms = Counter(r.form for _, r in scored)
        st.caption(f'Side model · {forms["ok"]} good form · {forms["hips_high"]} hips high · '
                   f'{forms["chest_high"]} chest high')
        return
    if failed:
        st.caption("Random Forest depth check is unavailable.")
    elif depth:
        counts = Counter(depth.values())
        st.html(f'<p class="pc-depth"><strong>Random Forest depth</strong> · '
                f'{counts["full_depth"]} full · {counts["shallow_depth"]} shallow · '
                f'{state.count - len(depth)} unassessed</p>')
    elif state.count:
        st.caption("Random Forest depth is available for front-view reps with enough visible frames.")


def side_summary(processor, token):
    cached = st.session_state.get("side_check")
    if cached is None or cached[0] != token:
        windows = processor.side_windows(token)
        try:
            results = predict_side_windows(environ.get("DEPTH_API_URL", "http://127.0.0.1:8000"), windows)
            failed = False
        except (OSError, ValueError, KeyError):
            results, failed = [{} for _ in windows], True
        cached = (token, results, failed)
        st.session_state["side_check"] = cached
    _, results, failed = cached
    st.subheader("Set summary")
    st.caption(f"{len(results)} completed repetitions detected after review. The live count is provisional.")
    if failed:
        st.caption("Side assessment service unavailable.")
    labels = {"ok": "Aligned", "high": "Too high", "low": "Sagging", "aligned": "Moves with hips",
              "leads": "Rises ahead of hips", "full": "Full depth", "shallow": "Shallow"}
    if results:
        st.table([{"Rep": index, **{title: labels.get(result.get(key), "Unassessed")
                  for key, title in (("hip", "Hips"), ("chest", "Chest"), ("depth", "Depth"))}}
                  for index, result in enumerate(results, 1)])


@st.fragment(run_every=0.35)
def training_panel(processor):
    ready = processor.camera_ready()
    state = processor.snapshot()
    busy = state.state in ("running", "countdown")
    depth = {}
    failed = False
    if state.state == "finished" and any(rep.features for rep in state.repetitions):
        cached = st.session_state.get("depth_check")
        if cached is None or cached[0] != state.token:
            try:
                depth = predict_depth(environ.get("DEPTH_API_URL", "http://127.0.0.1:8000"), state.repetitions)
            except (OSError, ValueError, KeyError):
                failed = True
            st.session_state["depth_check"] = (state.token, depth, failed)
        else:
            _, depth, failed = cached

    status = {
        "ready": "Ready to start" if ready else "Camera off",
        "countdown": "Get ready",
        "running": "Set in progress",
        "finished": "Set complete",
    }[state.state]
    value = state.remaining if state.state == "countdown" else state.count
    unit = "seconds" if state.state == "countdown" else "reps"
    view = VIEW_LABELS.get(state.view, "")
    st.html(f'<div class="pc-count pc-count--{state.state}" role="status" aria-live="polite">'
            f'<div class="pc-count-top"><span>{status}</span><span>{view}</span></div>'
            f'<div class="pc-value">{value}<small>{unit}</small></div></div>')
    if busy:
        label = "Cancel countdown" if state.state == "countdown" else "Stop"
        st.button(label, type="primary", width="stretch", key="finish_set", on_click=processor.stop)
    else:
        label = "New set" if state.state == "finished" else "Start set"
        st.button(label, type="primary", width="stretch", key="begin_set", disabled=not ready,
                  on_click=processor.start)

    audio_panel(key="workout_sound", data=dict(
        token=state.token, count=state.count, running=state.state == "running", cue=state.cue,
        serial=state.cue_serial,
    ))
    if state.state == "finished" and state.view == 1:
        side_summary(processor, state.token)
    else:
        st.html('<h2 class="pc-heading">Rep timeline</h2><p class="pc-caption">Estimated form score</p>')
        rep_strip(state.repetitions, depth)
    if state.state == "finished" and state.view != 1:
        summary(state, depth, failed)
        if state.count:
            with st.expander("Rep details"):
                for index, rep in enumerate(state.repetitions):
                    label = SIDE_LABELS.get(rep.form) if state.view == 1 else DEPTH_LABELS.get(depth.get(index))
                    score = f"{rep.score}/100" if rep.score is not None else "Unscored"
                    st.write(f"**Rep {index + 1}** · {label or 'Unassessed'} · {score}")

    with st.expander("Set settings", expanded=not busy and state.state == "ready"):
        choice = st.radio("Analysis view", list(VIEWS), horizontal=True, disabled=busy)
        st.caption(VIEW_HELP[choice])
        delay = st.slider("Start delay (seconds)", 0, 15, value=3, key="delay", disabled=busy)
        processor.configure(VIEWS[choice], delay)


def main():
    st.set_page_config(page_title="Push-up Coach", layout="wide")
    st.html(ROOT / "style.css")
    st.html('<header class="pc-header"><span class="pc-mark" aria-hidden="true"></span>'
            '<h1>Push-up Coach</h1><span class="pc-header-rule" aria-hidden="true"></span></header>')
    if "camera_session" not in st.session_state:
        st.session_state.camera_session = new_session()
    key, processor = st.session_state.camera_session
    with st.container(key="workspace"):
        camera_col, session_col = st.columns([1.65, 1], gap="medium", vertical_alignment="top")
        with camera_col, st.container(key="camera"):
            st.html('<h2 class="pc-heading">Training camera</h2>')
            camera_panel(key="training_camera", data={"key": key})
        with session_col, st.container(key="training"):
            training_panel(processor)


if __name__ == "__main__":
    main()
