"""
Student Focus Detection — Streamlit App
Run: streamlit run focus_detection_app.py

Dependencies:
    pip install streamlit transformers torch pillow opencv-python-headless
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from collections import deque
import threading

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Focus Lens",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Space+Grotesk:wght@500;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark canvas background */
.stApp { background: #0d0f14; color: #e8eaf0; }

/* Sidebar */
[data-testid="stSidebar"] { background: #13151c; border-right: 1px solid #1e2130; }

/* Metric cards */
.metric-card {
    background: #13151c;
    border: 1px solid #1e2130;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.metric-label { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: #5a6178; margin-bottom: 0.4rem; }
.metric-value { font-family: 'Space Grotesk', sans-serif; font-size: 2rem; font-weight: 700; }
.metric-value.focused  { color: #3ef08c; }
.metric-value.distracted { color: #f0553e; }
.metric-value.neutral-col { color: #e8eaf0; }

/* Status banner */
.status-banner {
    border-radius: 10px;
    padding: 0.6rem 1.2rem;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-align: center;
    margin-bottom: 0.75rem;
}
.status-focused    { background: #0f2d1e; color: #3ef08c; border: 1px solid #1b5e3b; }
.status-distracted { background: #2d100f; color: #f0553e; border: 1px solid #5e1b1b; }
.status-idle       { background: #1a1c26; color: #5a6178; border: 1px solid #1e2130; }

/* History bar */
.bar-row { display: flex; gap: 3px; margin-top: 0.5rem; }
.bar-seg {
    flex: 1; height: 10px; border-radius: 3px;
}
.bar-focused    { background: #3ef08c; }
.bar-distracted { background: #f0553e; }
.bar-idle       { background: #1e2130; }

/* Camera feed border */
.stImage img { border-radius: 10px; border: 1px solid #1e2130; }

/* Section headings */
.section-head {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5a6178;
    margin: 1.25rem 0 0.6rem;
}

/* Streamlit overrides */
div[data-testid="stMetric"] { background: #13151c; border-radius: 10px; padding: 0.8rem 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Model loader (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading emotion model…")
def load_classifier():
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "image-classification",
        model="dima806/facial_emotions_image_detection",
    )


FOCUS_LABELS      = {"happy", "neutral", "surprise"}
DISTRACTED_LABELS = {"sad", "fear", "disgust", "angry"}
HISTORY_LEN       = 30          # number of recent frames to display in history bar


def predict_focus(classifier, pil_img):
    results   = classifier(pil_img)
    top       = results[0]
    label     = top["label"].lower()
    score     = top["score"]
    all_scores = {r["label"].lower(): r["score"] for r in results}
    if label in FOCUS_LABELS:
        state = "FOCUSED"
    elif label in DISTRACTED_LABELS:
        state = "DISTRACTED"
    else:
        state = "NEUTRAL"
    return state, label, score, all_scores


def draw_overlay(frame_bgr, state, emotion, conf):
    """Burn a minimal HUD onto the frame (green / red tint + text)."""
    overlay = frame_bgr.copy()
    color   = (62, 240, 140) if state == "FOCUSED" else (62, 85, 240)  # BGR
    cv2.rectangle(overlay, (0, 0), (frame_bgr.shape[1], frame_bgr.shape[0]), color, 3)
    label_str = f"{state}  •  {emotion}  {conf:.0%}"
    cv2.putText(overlay, label_str, (16, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return overlay


# ── Sidebar controls ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Focus Lens")
    st.caption("Real-time student attention monitor")
    st.divider()

    camera_idx = st.selectbox("Camera source", [0, 1, 2], index=0,
                              help="0 = built-in webcam")
    run_analysis = st.checkbox("Enable emotion analysis", value=True,
                               help="Uncheck to reduce CPU load (camera still streams)")
    frame_skip   = st.slider("Analyse every N frames", 1, 10, 3,
                             help="Higher = faster streaming, lower accuracy update rate")
    show_scores  = st.checkbox("Show all emotion scores", value=False)
    st.divider()
    st.markdown('<p class="section-head">Thresholds</p>', unsafe_allow_html=True)
    focus_set = st.multiselect("Focused emotions",
                               ["happy", "neutral", "surprise", "sad", "fear", "disgust", "angry"],
                               default=["happy", "neutral", "surprise"])
    distract_set = st.multiselect("Distracted emotions",
                                  ["happy", "neutral", "surprise", "sad", "fear", "disgust", "angry"],
                                  default=["sad", "fear", "disgust", "angry"])
    st.divider()
    start_btn = st.button("▶  Start camera", use_container_width=True, type="primary")
    stop_btn  = st.button("⏹  Stop",         use_container_width=True)


# ── Session state ───────────────────────────────────────────────────────────────
if "running"      not in st.session_state: st.session_state.running      = False
if "history"      not in st.session_state: st.session_state.history      = deque(maxlen=HISTORY_LEN)
if "total_frames" not in st.session_state: st.session_state.total_frames = 0
if "focused_cnt"  not in st.session_state: st.session_state.focused_cnt  = 0
if "distract_cnt" not in st.session_state: st.session_state.distract_cnt = 0

if start_btn:
    st.session_state.running      = True
    st.session_state.history      = deque(maxlen=HISTORY_LEN)
    st.session_state.total_frames = 0
    st.session_state.focused_cnt  = 0
    st.session_state.distract_cnt = 0

if stop_btn:
    st.session_state.running = False


# ── Main layout ─────────────────────────────────────────────────────────────────
st.markdown("# Focus Lens")
st.caption("Emotion-based attention tracking · powered by dima806/facial_emotions_image_detection")

col_feed, col_panel = st.columns([3, 2], gap="large")

with col_feed:
    status_placeholder = st.empty()
    feed_placeholder   = st.empty()

with col_panel:
    st.markdown('<p class="section-head">Session stats</p>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        focused_ph = st.empty()
    with m2:
        distract_ph = st.empty()
    with m3:
        pct_ph = st.empty()

    st.markdown('<p class="section-head">Attention history (last 30 frames)</p>', unsafe_allow_html=True)
    history_ph = st.empty()

    if show_scores:
        st.markdown('<p class="section-head">Live emotion scores</p>', unsafe_allow_html=True)
        scores_ph = st.empty()
    else:
        scores_ph = None

    st.markdown('<p class="section-head">Current emotion</p>', unsafe_allow_html=True)
    emotion_ph = st.empty()


def render_stats():
    total = st.session_state.total_frames or 1
    f     = st.session_state.focused_cnt
    d     = st.session_state.distract_cnt
    pct   = int(f / total * 100)

    focused_ph.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Focused</div>
      <div class="metric-value focused">{f}</div>
    </div>""", unsafe_allow_html=True)

    distract_ph.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Distracted</div>
      <div class="metric-value distracted">{d}</div>
    </div>""", unsafe_allow_html=True)

    pct_ph.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Focus %</div>
      <div class="metric-value {'focused' if pct >= 50 else 'distracted'}">{pct}%</div>
    </div>""", unsafe_allow_html=True)


def render_history():
    segs = []
    for s in st.session_state.history:
        cls = "bar-focused" if s == "FOCUSED" else ("bar-distracted" if s == "DISTRACTED" else "bar-idle")
        segs.append(f'<div class="bar-seg {cls}"></div>')
    # Pad to HISTORY_LEN
    while len(segs) < HISTORY_LEN:
        segs.insert(0, '<div class="bar-seg bar-idle"></div>')
    history_ph.markdown(f'<div class="bar-row">{"".join(segs)}</div>', unsafe_allow_html=True)


# ── Idle state ──────────────────────────────────────────────────────────────────
if not st.session_state.running:
    status_placeholder.markdown(
        '<div class="status-banner status-idle">Camera off — press Start to begin</div>',
        unsafe_allow_html=True)
    feed_placeholder.image("https://placehold.co/640x480/0d0f14/1e2130?text=No+feed",
                           use_container_width=True)
    render_stats()
    render_history()
    st.stop()


# ── Live loop ───────────────────────────────────────────────────────────────────
classifier = load_classifier() if run_analysis else None

# Override threshold sets from sidebar
FOCUS_LABELS      = set(focus_set)
DISTRACTED_LABELS = set(distract_set)

cap = cv2.VideoCapture(int(camera_idx))
if not cap.isOpened():
    st.error(f"Could not open camera {camera_idx}. Check your camera index in the sidebar.")
    st.stop()

frame_n    = 0
last_state = "IDLE"
last_label = "—"
last_conf  = 0.0
last_scores = {}

try:
    while st.session_state.running:
        ret, frame_bgr = cap.read()
        if not ret:
            st.warning("Camera disconnected.")
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_n  += 1
        st.session_state.total_frames += 1

        if run_analysis and classifier and (frame_n % frame_skip == 0):
            pil_img = Image.fromarray(frame_rgb)
            last_state, last_label, last_conf, last_scores = predict_focus(classifier, pil_img)
            st.session_state.history.append(last_state)
            if last_state == "FOCUSED":
                st.session_state.focused_cnt += 1
            elif last_state == "DISTRACTED":
                st.session_state.distract_cnt += 1

        # Overlay
        if run_analysis:
            display = draw_overlay(frame_bgr, last_state, last_label, last_conf)
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        else:
            display_rgb = frame_rgb

        # ── Render ──────────────────────────────────────────────────────────
        if last_state == "FOCUSED":
            banner_cls = "status-focused"
            banner_txt = f"🟢 FOCUSED — {last_label} ({last_conf:.0%})"
        elif last_state == "DISTRACTED":
            banner_cls = "status-distracted"
            banner_txt = f"🔴 DISTRACTED — {last_label} ({last_conf:.0%})"
        else:
            banner_cls = "status-idle"
            banner_txt = "⬤ Analysing…"

        status_placeholder.markdown(
            f'<div class="status-banner {banner_cls}">{banner_txt}</div>',
            unsafe_allow_html=True)

        feed_placeholder.image(display_rgb, channels="RGB", use_container_width=True)

        render_stats()
        render_history()
        emotion_ph.metric("Top emotion", last_label.capitalize(), f"{last_conf:.0%}")

        if scores_ph and last_scores:
            score_rows = "\n".join(
                f"| {e.capitalize()} | {'█' * int(s * 20):<20} | {s:.1%} |"
                for e, s in sorted(last_scores.items(), key=lambda x: -x[1])
            )
            scores_ph.markdown(f"| Emotion | | Score |\n|---|---|---|\n{score_rows}")

        time.sleep(0.03)  # ~30 fps cap

finally:
    cap.release()
    st.session_state.running = False