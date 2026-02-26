"""
SurgiScan Dashboard - Surgical Tool Detection + GenAI Report Generator
Run with: streamlit run dashboard.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os
from collections import Counter
import pathlib
import json
from groq import Groq

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SurgiScan",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0a0e14;
    color: #e2e8f0;
  }
  section[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #1e2a3a;
  }
  .surgiscan-header {
    display: flex; align-items: baseline; gap: 12px; margin-bottom: 2rem;
  }
  .surgiscan-title {
    font-size: 2.4rem; font-weight: 800; letter-spacing: -0.5px;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .surgiscan-tag {
    font-family: 'DM Mono', monospace; font-size: 0.7rem; color: #38bdf8;
    border: 1px solid #38bdf8; padding: 2px 8px; border-radius: 3px;
    letter-spacing: 2px; text-transform: uppercase; opacity: 0.7;
  }
  .metric-card {
    background: #0d1117; border: 1px solid #1e2a3a; border-radius: 8px;
    padding: 1rem 1.25rem; text-align: center; transition: border-color 0.2s;
  }
  .metric-card:hover { border-color: #38bdf8; }
  .metric-value {
    font-size: 2rem; font-weight: 800; color: #38bdf8;
    font-family: 'DM Mono', monospace; line-height: 1;
  }
  .metric-label {
    font-size: 0.7rem; letter-spacing: 2px; text-transform: uppercase;
    color: #64748b; margin-top: 4px;
  }
  .tool-badge {
    display: inline-block; padding: 4px 10px; border-radius: 4px;
    font-family: 'DM Mono', monospace; font-size: 0.78rem; font-weight: 500; margin: 3px;
  }
  .section-label {
    font-size: 0.65rem; letter-spacing: 3px; text-transform: uppercase;
    color: #475569; margin-bottom: 0.5rem; font-family: 'DM Mono', monospace;
  }
  .stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1); color: white;
    border: none; border-radius: 6px; font-family: 'Syne', sans-serif;
    font-weight: 600; letter-spacing: 0.5px; padding: 0.5rem 1.5rem; width: 100%;
  }
  .stButton > button:hover { opacity: 0.9; }
  div[data-testid="stImage"] img { border-radius: 8px; border: 1px solid #1e2a3a; }
  .status-live {
    display: inline-flex; align-items: center; gap: 6px; background: #052e16;
    border: 1px solid #16a34a; color: #4ade80; padding: 4px 12px;
    border-radius: 20px; font-size: 0.75rem; font-family: 'DM Mono', monospace; letter-spacing: 1px;
  }
  .dot-live {
    width: 7px; height: 7px; background: #4ade80; border-radius: 50%;
    animation: pulse 1.4s infinite;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
  .report-container {
    background: #0d1117; border: 1px solid #1e2a3a; border-radius: 10px;
    padding: 2rem; margin-top: 1rem;
  }
  .report-header {
    border-bottom: 1px solid #1e2a3a; padding-bottom: 1rem; margin-bottom: 1.5rem;
  }
  .report-title { font-size: 1.3rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
  .report-meta { font-family: 'DM Mono', monospace; font-size: 0.7rem; color: #475569; letter-spacing: 1px; }
  .report-section { margin-bottom: 1.5rem; }
  .report-section-title {
    font-size: 0.65rem; letter-spacing: 3px; text-transform: uppercase;
    color: #38bdf8; margin-bottom: 0.5rem; font-family: 'DM Mono', monospace;
  }
  .report-body { color: #94a3b8; font-size: 0.9rem; line-height: 1.7; }
  .flag-item {
    background: #450a0a; border: 1px solid #dc262633; border-radius: 6px;
    padding: 0.5rem 1rem; margin-bottom: 6px; color: #fca5a5; font-size: 0.85rem;
  }
  .flag-none {
    background: #052e16; border: 1px solid #16a34a33; border-radius: 6px;
    padding: 0.5rem 1rem; color: #4ade80; font-size: 0.85rem;
  }
  .stTabs [data-baseweb="tab-list"] {
    background: #0d1117; border-bottom: 1px solid #1e2a3a; gap: 0;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent; color: #475569;
    font-family: 'DM Mono', monospace; font-size: 0.75rem; letter-spacing: 2px;
    text-transform: uppercase; padding: 0.75rem 1.5rem;
    border-bottom: 2px solid transparent;
  }
  .stTabs [aria-selected="true"] {
    color: #38bdf8 !important; border-bottom: 2px solid #38bdf8 !important;
    background: transparent !important;
  }
  hr { border-color: #1e2a3a; }
</style>
""", unsafe_allow_html=True)

# ── Tool color map ─────────────────────────────────────────────────────────────
TOOL_COLORS = {
    "Bipolar":      ("#fbbf24", "#451a03"),
    "Clipper":      ("#a78bfa", "#2e1065"),
    "Grasper":      ("#38bdf8", "#082f49"),
    "Hook":         ("#f472b6", "#500724"),
    "Irrigator":    ("#34d399", "#064e3b"),
    "Scissors":     ("#fb923c", "#431407"),
    "Specimen Bag": ("#94a3b8", "#0f172a"),
}

# ── Phase inference ────────────────────────────────────────────────────────────
def infer_phase(tool_counts: dict) -> str:
    tools = set(tool_counts.keys())
    if "Clipper" in tools:
        return "Clipping & Cutting"
    elif "Specimen Bag" in tools:
        return "Gallbladder Packaging / Retraction"
    elif "Scissors" in tools:
        return "Gallbladder Dissection"
    elif "Hook" in tools and "Grasper" in tools:
        return "Calot Triangle Dissection"
    elif "Irrigator" in tools:
        return "Cleaning & Coagulation"
    elif "Bipolar" in tools:
        return "Coagulation / Haemostasis"
    elif "Grasper" in tools:
        return "Preparation / Retraction"
    return "Unknown"

# ── Load YOLO model ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)

# ── Groq report generator ──────────────────────────────────────────────────────
def generate_report(api_key: str, detection_data: dict) -> dict:
    client = Groq(api_key=api_key)

    prompt = f"""You are an expert surgical AI assistant analyzing laparoscopic cholecystectomy procedure data.

DETECTION DATA:
- Total frames analyzed: {detection_data['frames']}
- Total instrument detections: {detection_data['total_detections']}
- Average detection confidence: {detection_data['avg_conf']:.2f}
- Instruments detected: {json.dumps(detection_data['tool_counts'], indent=2)}
- Inferred surgical phase: {detection_data['inferred_phase']}
- Unique instrument types: {detection_data['unique_tools']}

Respond with ONLY a valid JSON object. No markdown, no code fences, no extra text whatsoever.
Use exactly this structure:
{{
  "procedure_summary": "2-3 sentence clinical summary of the procedure based on instruments used",
  "instruments_analysis": "2-3 sentences analyzing instrument usage patterns and what they suggest about procedure progress",
  "phase_assessment": "1-2 sentences about the inferred surgical phase and confidence",
  "clinical_observations": "2-3 sentences of clinical observations based on detection patterns",
  "flags": [],
  "recommendations": "1-2 sentences of recommendations for surgical team or next steps",
  "risk_level": "LOW or MEDIUM or HIGH"
}}

If no flags or concerns exist, set flags to an empty list [].
Be clinically precise. Base analysis only on the data provided."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='margin-bottom:1.5rem'>
      <div style='font-size:1.3rem;font-weight:800;background:linear-gradient(90deg,#38bdf8,#818cf8);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent'>SurgiScan</div>
      <div style='font-family:DM Mono,monospace;font-size:0.65rem;color:#475569;letter-spacing:2px'>
        SURGICAL AI · v0.2
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Model</div>", unsafe_allow_html=True)
    default_model = str(pathlib.Path.home() / "surgiscan/runs/detect/outputs/yolo_training/tool_detector_v2/weights/best.pt")
    model_path = st.text_input("Model path", value=default_model, label_visibility="collapsed")

    st.markdown("<div class='section-label' style='margin-top:1rem'>Detection Settings</div>", unsafe_allow_html=True)
    conf_thresh = st.slider("Confidence threshold", 0.10, 0.90, 0.30, 0.05)
    iou_thresh  = st.slider("NMS IoU threshold",    0.10, 0.90, 0.45, 0.05)

    st.markdown("<div class='section-label' style='margin-top:1rem'>Groq API Key</div>", unsafe_allow_html=True)
    api_key = st.text_input("", type="password", placeholder="gsk_...", label_visibility="collapsed")
    if api_key:
        st.markdown("<div style='color:#4ade80;font-family:DM Mono,monospace;font-size:0.7rem'>✓ API key set</div>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='color:#475569;font-family:DM Mono,monospace;font-size:0.7rem;line-height:1.6'>
          Free key at<br>console.groq.com
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-label' style='margin-top:1rem'>Input Mode</div>", unsafe_allow_html=True)
    mode = st.radio("", ["📷 Image", "🎥 Video"], label_visibility="collapsed")

    st.markdown("---")
    if st.button("↺ Reset Stats"):
        for key in ["total_det", "frames_proc", "unique_tools", "avg_conf",
                    "last_file", "last_results", "last_annotated",
                    "video_counts", "report_data"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style='font-family:DM Mono,monospace;font-size:0.7rem;color:#334155;line-height:1.8'>
      YOLOv8s · 11.1M params<br>
      Trained on Cholec80 subset<br>
      7 surgical tool classes<br>
      416×416 · MPS (Apple M2)<br>
      Llama 3.1 · Groq · Report Gen
    </div>
    """, unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
try:
    model = load_model(model_path)
    model_ok = True
except Exception as e:
    model_ok = False
    st.error(f"Could not load model: {e}")

# ── Main header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class='surgiscan-header'>
  <div class='surgiscan-title'>SurgiScan</div>
  <div class='surgiscan-tag'>v0.2</div>
</div>
<p style='color:#475569;font-size:0.9rem;margin-top:-1rem;margin-bottom:2rem'>
  Real-time surgical instrument detection · AI-powered procedure reports
</p>
""", unsafe_allow_html=True)

# ── Metrics ────────────────────────────────────────────────────────────────────
total_det    = st.session_state.get("total_det", 0)
frames_proc  = st.session_state.get("frames_proc", 0)
unique_tools = st.session_state.get("unique_tools", set())
avg_conf     = st.session_state.get("avg_conf", 0.0)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{total_det}</div><div class='metric-label'>Detections</div></div>", unsafe_allow_html=True)
with m2:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{frames_proc}</div><div class='metric-label'>Frames</div></div>", unsafe_allow_html=True)
with m3:
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{len(unique_tools)}</div><div class='metric-label'>Tool Types</div></div>", unsafe_allow_html=True)
with m4:
    conf_display = f"{avg_conf:.2f}" if avg_conf > 0 else "—"
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{conf_display}</div><div class='metric-label'>Avg Conf</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_detect, tab_report = st.tabs(["🔍  DETECTION", "📋  AI REPORT"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_detect:
    if "📷" in mode:
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.markdown("<div class='section-label'>Upload Frame</div>", unsafe_allow_html=True)
            uploaded = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

            if uploaded and model_ok:
                file_id = uploaded.name + str(uploaded.size)
                if st.session_state.get("last_file") != file_id:
                    img_np  = np.array(Image.open(uploaded).convert("RGB"))
                    results = model.predict(img_np, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]

                    dets = []
                    for box in results.boxes:
                        cls_id = int(box.cls[0])
                        name   = results.names[cls_id]
                        conf   = float(box.conf[0])
                        dets.append({"tool": name, "conf": conf})

                    st.session_state["last_file"]      = file_id
                    st.session_state["last_results"]   = dets
                    st.session_state["last_annotated"] = results.plot(line_width=2, font_size=10)
                    st.session_state["total_det"]      = len(dets)
                    st.session_state["frames_proc"]    = 1
                    st.session_state["avg_conf"]       = float(np.mean([d["conf"] for d in dets])) if dets else 0.0
                    st.session_state["unique_tools"]   = set(d["tool"] for d in dets)
                    st.session_state.pop("report_data", None)

                annotated = st.session_state.get("last_annotated")
                if annotated is not None:
                    st.image(annotated, caption="Detected instruments", use_container_width=True)
            else:
                st.markdown("""
                <div style='border:2px dashed #1e2a3a;border-radius:8px;padding:3rem;
                            text-align:center;color:#334155'>
                  <div style='font-size:2rem;margin-bottom:0.5rem'>🔬</div>
                  <div style='font-family:DM Mono,monospace;font-size:0.8rem;letter-spacing:1px'>
                    Drop a surgical frame here
                  </div>
                </div>
                """, unsafe_allow_html=True)

        with col_right:
            st.markdown("<div class='section-label'>Detections</div>", unsafe_allow_html=True)
            dets = st.session_state.get("last_results", [])

            if dets:
                counts   = Counter(d["tool"] for d in dets)
                max_conf = {}
                for d in dets:
                    max_conf[d["tool"]] = max(max_conf.get(d["tool"], 0), d["conf"])
                for tool, count in sorted(counts.items(), key=lambda x: -x[1]):
                    fg, bg = TOOL_COLORS.get(tool, ("#e2e8f0", "#1e2a3a"))
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;align-items:center;"
                        f"background:{bg};border:1px solid {fg}33;border-radius:6px;"
                        f"padding:0.6rem 1rem;margin-bottom:6px'>"
                        f"<span style='font-weight:600;color:{fg}'>{tool}</span>"
                        f"<span style='font-family:DM Mono,monospace;font-size:0.75rem;color:{fg}99'>"
                        f"×{count} · {max_conf[tool]:.2f}</span></div>",
                        unsafe_allow_html=True
                    )
                phase = infer_phase(dict(Counter(d["tool"] for d in dets)))
                st.markdown(f"""
                <div style='margin-top:1rem;background:#0f172a;border:1px solid #38bdf833;
                            border-radius:6px;padding:0.75rem 1rem'>
                  <div style='font-family:DM Mono,monospace;font-size:0.6rem;
                              letter-spacing:2px;color:#38bdf8;margin-bottom:4px'>INFERRED PHASE</div>
                  <div style='font-weight:600;color:#e2e8f0'>{phase}</div>
                </div>
                """, unsafe_allow_html=True)

            elif not dets and uploaded:
                st.markdown("<div style='color:#475569;font-size:0.85rem'>No instruments detected. Try lowering the confidence slider.</div>", unsafe_allow_html=True)
            elif not uploaded:
                st.markdown("<div style='color:#334155;font-family:DM Mono,monospace;font-size:0.8rem'>Waiting for image...</div>", unsafe_allow_html=True)

            st.markdown("<br><div class='section-label'>Tool Palette</div>", unsafe_allow_html=True)
            badges = ""
            for tool, (fg, bg) in TOOL_COLORS.items():
                badges += f"<span class='tool-badge' style='background:{bg};color:{fg};border:1px solid {fg}44'>{tool}</span>"
            st.markdown(f"<div>{badges}</div>", unsafe_allow_html=True)

    elif "🎥" in mode:
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.markdown("<div class='section-label'>Upload Video</div>", unsafe_allow_html=True)
            video_file = st.file_uploader("", type=["mp4", "avi", "mov"], label_visibility="collapsed")

            if video_file and model_ok:
                file_id = video_file.name + str(video_file.size)
                if st.session_state.get("last_file") != file_id:
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tfile.write(video_file.read())
                    tfile.close()

                    cap          = cv2.VideoCapture(tfile.name)
                    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                    st.markdown(
                        f"<div class='status-live'><div class='dot-live'></div>PROCESSING · {total_frames} frames</div>",
                        unsafe_allow_html=True
                    )

                    frame_ph = st.empty()
                    prog     = st.progress(0)

                    detections_log  = []
                    all_tool_counts = Counter()
                    all_confs       = []
                    frame_idx       = 0
                    skip            = max(1, int(fps // 5))

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if frame_idx % skip == 0:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            results   = model.predict(frame_rgb, conf=conf_thresh, iou=iou_thresh, verbose=False)[0]
                            frame_ph.image(cv2.cvtColor(results.plot(line_width=2), cv2.COLOR_BGR2RGB), use_container_width=True)
                            for box in results.boxes:
                                cls_id = int(box.cls[0])
                                name   = results.names[cls_id]
                                conf   = float(box.conf[0])
                                detections_log.append({"frame": frame_idx, "tool": name, "conf": conf})
                                all_tool_counts[name] += 1
                                all_confs.append(conf)
                        prog.progress(min(frame_idx / max(total_frames, 1), 1.0))
                        frame_idx += 1

                    cap.release()
                    os.unlink(tfile.name)
                    prog.progress(1.0)

                    st.session_state["last_file"]    = file_id
                    st.session_state["total_det"]    = len(detections_log)
                    st.session_state["frames_proc"]  = frame_idx
                    st.session_state["unique_tools"] = set(all_tool_counts.keys())
                    st.session_state["avg_conf"]     = float(np.mean(all_confs)) if all_confs else 0.0
                    st.session_state["video_counts"] = dict(all_tool_counts)
                    st.session_state.pop("report_data", None)

        with col_right:
            st.markdown("<div class='section-label'>Tool Frequency</div>", unsafe_allow_html=True)
            video_counts = st.session_state.get("video_counts", {})
            if video_counts:
                total = sum(video_counts.values())
                for tool, count in sorted(video_counts.items(), key=lambda x: -x[1]):
                    fg, bg = TOOL_COLORS.get(tool, ("#e2e8f0", "#1e2a3a"))
                    pct = count / total * 100
                    st.markdown(
                        f"<div style='background:{bg};border:1px solid {fg}33;border-radius:6px;"
                        f"padding:0.6rem 1rem;margin-bottom:6px'>"
                        f"<div style='display:flex;justify-content:space-between'>"
                        f"<span style='font-weight:600;color:{fg}'>{tool}</span>"
                        f"<span style='font-family:DM Mono,monospace;font-size:0.75rem;color:{fg}99'>"
                        f"{count} · {pct:.1f}%</span></div>"
                        f"<div style='background:{fg}22;border-radius:2px;height:3px;margin-top:6px'>"
                        f"<div style='background:{fg};height:3px;width:{pct:.1f}%;border-radius:2px'></div>"
                        f"</div></div>",
                        unsafe_allow_html=True
                    )
                phase = infer_phase(video_counts)
                st.markdown(f"""
                <div style='margin-top:1rem;background:#0f172a;border:1px solid #38bdf833;
                            border-radius:6px;padding:0.75rem 1rem'>
                  <div style='font-family:DM Mono,monospace;font-size:0.6rem;
                              letter-spacing:2px;color:#38bdf8;margin-bottom:4px'>INFERRED PHASE</div>
                  <div style='font-weight:600;color:#e2e8f0'>{phase}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("<div style='color:#334155;font-family:DM Mono,monospace;font-size:0.8rem'>Waiting for video...</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    has_detections = st.session_state.get("total_det", 0) > 0

    if not has_detections:
        st.markdown("""
        <div style='border:2px dashed #1e2a3a;border-radius:8px;padding:3rem;
                    text-align:center;color:#334155;margin-top:1rem'>
          <div style='font-size:2rem;margin-bottom:0.5rem'>📋</div>
          <div style='font-family:DM Mono,monospace;font-size:0.8rem;letter-spacing:1px'>
            Run detection first, then generate report
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        dets         = st.session_state.get("last_results") or []
        video_counts = st.session_state.get("video_counts") or {}
        tool_counts  = dict(Counter(d["tool"] for d in dets)) if dets else video_counts
        phase        = infer_phase(tool_counts)

        detection_data = {
            "frames":           st.session_state.get("frames_proc", 1),
            "total_detections": st.session_state.get("total_det", 0),
            "avg_conf":         st.session_state.get("avg_conf", 0.0),
            "tool_counts":      tool_counts,
            "inferred_phase":   phase,
            "unique_tools":     len(st.session_state.get("unique_tools", set())),
        }

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.markdown(f"<div class='metric-card'><div class='metric-value' style='font-size:1.2rem'>{detection_data['total_detections']}</div><div class='metric-label'>Total Detections</div></div>", unsafe_allow_html=True)
        with col_s2:
            st.markdown(f"<div class='metric-card'><div class='metric-value' style='font-size:1.2rem'>{detection_data['unique_tools']}</div><div class='metric-label'>Instrument Types</div></div>", unsafe_allow_html=True)
        with col_s3:
            short_phase = phase[:18] + ('…' if len(phase) > 18 else '')
            st.markdown(f"<div class='metric-card'><div class='metric-value' style='font-size:1rem;color:#818cf8'>{short_phase}</div><div class='metric-label'>Inferred Phase</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not api_key:
            st.markdown("""
            <div style='background:#0d1117;border:1px solid #fbbf2433;border-radius:8px;
                        padding:1rem 1.25rem;color:#fbbf24;font-size:0.85rem'>
              ⚠ Add your free Groq API key in the sidebar to generate AI reports.<br>
              <span style='color:#475569;font-size:0.75rem'>
                Get it free at console.groq.com → API Keys
              </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            col_btn, _ = st.columns([1, 2])
            with col_btn:
                generate_btn = st.button("✦ Generate AI Report")

            if generate_btn:
                with st.spinner("Analyzing procedure with Llama 3.1..."):
                    try:
                        report = generate_report(api_key, detection_data)
                        st.session_state["report_data"] = report
                    except Exception as e:
                        st.error(f"Report generation failed: {e}")

        report = st.session_state.get("report_data")
        if report:
            risk       = report.get("risk_level", "LOW")
            risk_color = {"LOW": "#4ade80", "MEDIUM": "#fbbf24", "HIGH": "#f87171"}.get(risk, "#4ade80")
            risk_bg    = {"LOW": "#052e16", "MEDIUM": "#451a03", "HIGH": "#450a0a"}.get(risk, "#052e16")

            st.markdown(f"""
            <div class='report-container'>
              <div class='report-header'>
                <div style='display:flex;justify-content:space-between;align-items:flex-start'>
                  <div>
                    <div class='report-title'>Surgical Procedure Report</div>
                    <div class='report-meta'>LAPAROSCOPIC CHOLECYSTECTOMY · AI-GENERATED · SURGISCAN v0.2</div>
                  </div>
                  <div style='background:{risk_bg};border:1px solid {risk_color}44;border-radius:6px;
                              padding:6px 14px;text-align:center'>
                    <div style='font-family:DM Mono,monospace;font-size:0.6rem;letter-spacing:2px;color:{risk_color}'>RISK</div>
                    <div style='font-weight:800;color:{risk_color};font-size:1rem'>{risk}</div>
                  </div>
                </div>
              </div>
              <div class='report-section'>
                <div class='report-section-title'>Procedure Summary</div>
                <div class='report-body'>{report.get('procedure_summary', '—')}</div>
              </div>
              <div class='report-section'>
                <div class='report-section-title'>Instrument Analysis</div>
                <div class='report-body'>{report.get('instruments_analysis', '—')}</div>
              </div>
              <div class='report-section'>
                <div class='report-section-title'>Phase Assessment</div>
                <div class='report-body'>{report.get('phase_assessment', '—')}</div>
              </div>
              <div class='report-section'>
                <div class='report-section-title'>Clinical Observations</div>
                <div class='report-body'>{report.get('clinical_observations', '—')}</div>
              </div>
              <div class='report-section'>
                <div class='report-section-title'>Flags &amp; Alerts</div>
            """, unsafe_allow_html=True)

            flags = report.get("flags", [])
            if flags:
                for flag in flags:
                    st.markdown(f"<div class='flag-item'>⚠ {flag}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='flag-none'>✓ No flags or concerns identified</div>", unsafe_allow_html=True)

            st.markdown(f"""
              <div class='report-section' style='margin-top:1rem'>
                <div class='report-section-title'>Recommendations</div>
                <div class='report-body'>{report.get('recommendations', '—')}</div>
              </div>
              <div style='border-top:1px solid #1e2a3a;margin-top:1.5rem;padding-top:1rem;
                          font-family:DM Mono,monospace;font-size:0.65rem;color:#1e293b'>
                GENERATED BY SURGISCAN AI · LLAMA 3.1 VIA GROQ · NOT FOR CLINICAL USE
              </div>
            </div>
            """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0'>
  <div style='font-family:DM Mono,monospace;font-size:0.65rem;color:#1e2a3a'>
    SURGISCAN · SURGICAL AI PLATFORM
  </div>
  <div style='font-family:DM Mono,monospace;font-size:0.65rem;color:#1e2a3a'>
    YOLOv8 · CHOLEC80 · LLAMA 3.1 · GROQ
  </div>
</div>
""", unsafe_allow_html=True)
