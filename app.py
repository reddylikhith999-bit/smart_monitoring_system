from collections import Counter
from pathlib import Path
import tempfile

import cv2
from PIL import Image
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Road Safety Dashboard",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_model(custom_weights_bytes: bytes | None = None):
    if custom_weights_bytes is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
            tmp.write(custom_weights_bytes)
            return YOLO(tmp.name), "Uploaded custom weights (.pt)"

    project_dir = Path(__file__).resolve().parent
    candidate_paths = [
        project_dir / "models" / "best.pt",
        project_dir / "weights" / "best.pt",
        project_dir
        / "runs"
        / "detect"
        / "runs"
        / "road_safety-2"
        / "weights"
        / "best.pt",
    ]

    for path in candidate_paths:
        if path.exists():
            return YOLO(str(path)), f"Trained model ({path.relative_to(project_dir)})"

    # Fallback to pretrained YOLOv8n so the app still runs when runs/ is gitignored
    return YOLO("yolov8n.pt"), "Default pretrained weights (yolov8n.pt)"


def render_dashboard(counts: Counter, source_type: str, frames_analyzed: int = 1):
    """Displays KPIs, a breakdown chart/table, and a safety conclusion."""
    total_detections = sum(counts.values())

    no_helmet_count = sum(
        v
        for k, v in counts.items()
        if any(
            term in k.lower()
            for term in ["no_helmet", "no-helmet", "no helmet", "without"]
        )
    )
    helmet_count = sum(
        v
        for k, v in counts.items()
        if "helmet" in k.lower()
        and not any(
            term in k.lower()
            for term in ["no_helmet", "no-helmet", "no helmet", "without"]
        )
    )

    st.divider()
    st.subheader("📊 Detection Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Detections", total_detections)
    col2.metric("Unique Classes", len(counts))
    col3.metric("Helmets Detected", helmet_count)
    col4.metric(
        "Safety Violations (No Helmet)",
        no_helmet_count,
        delta=f"-{no_helmet_count}" if no_helmet_count > 0 else "0",
        delta_color="inverse",
    )

    if total_detections > 0:
        df = pd.DataFrame(
            [
                {"Object Class": cls_name, "Count": count}
                for cls_name, count in counts.most_common()
            ]
        )

        chart_col, table_col = st.columns([2, 1])
        with chart_col:
            st.markdown("**Detections by Category**")
            st.bar_chart(df.set_index("Object Class"))
        with table_col:
            st.markdown("**Detailed Breakdown**")
            st.dataframe(df, width="stretch", hide_index=True)

    st.subheader("📝 Safety Conclusion")
    if total_detections == 0:
        st.info(
            "No road objects, vehicles, or riders were detected at the selected confidence threshold."
        )
    else:
        most_common_item, most_common_qty = counts.most_common(1)[0]
        scope_text = (
            f"across **{frames_analyzed}** analyzed video frames"
            if source_type == "video"
            else "in the uploaded image"
        )

        if no_helmet_count > 0:
            st.error(
                f"**Action Required:** Detected **{no_helmet_count}** potential helmet violation(s) {scope_text}. "
                f"Overall, **{total_detections}** objects were logged, with **{most_common_item}** appearing most frequently ({most_common_qty}x)."
            )
        elif helmet_count > 0:
            st.success(
                f"**Good Compliance:** All detected riders appear to be wearing helmets (**{helmet_count}** detected) {scope_text}. "
                f"A total of **{total_detections}** road objects were recorded, led by **{most_common_item}** ({most_common_qty}x)."
            )
        else:
            st.info(
                f"**Traffic Overview:** Logged **{total_detections}** road objects {scope_text}, primarily **{most_common_item}** ({most_common_qty}x). "
                "No helmet-specific violations were flagged."
            )


# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Settings")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
    )
    frame_skip = st.slider(
        "Video Frame Interval",
        min_value=1,
        max_value=30,
        value=5,
        help="Process every Nth frame in videos for faster analysis.",
    )
    uploaded_weights = st.file_uploader(
        "Custom YOLO Weights (.pt, optional)",
        type=["pt"],
    )

# --- Main Header ---
st.title("🚦 Smart Road Safety Dashboard")
st.caption(
    "Upload road imagery or traffic footage to monitor compliance, object counts, and safety metrics."
)

weights_bytes = uploaded_weights.getvalue() if uploaded_weights else None
model, model_source = load_model(weights_bytes)
st.caption(f"Active model: **{model_source}**")

uploaded_file = st.file_uploader(
    "Upload Road Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
)

if uploaded_file:
    file_extension = Path(uploaded_file.name).suffix.lower()

    if file_extension in [".jpg", ".jpeg", ".png"]:
        image = Image.open(uploaded_file).convert("RGB")
        result = model.predict(image, conf=conf_threshold, verbose=False)[0]
        marked_image = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(image, caption="Original Image", width="stretch")
        with img_col2:
            st.image(
                marked_image,
                caption="Analyzed Output",
                width="stretch",
            )

        detected_classes = [
            model.names[int(box.cls[0])] for box in result.boxes
        ]
        render_dashboard(Counter(detected_classes), source_type="image")

    else:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=file_extension
        ) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            video_path = temp_file.name

        video = cv2.VideoCapture(video_path)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        progress_bar = st.progress(0, text="Analyzing video...")
        frame_display = st.empty()

        frame_number = 0
        analyzed_count = 0
        aggregated_counts = Counter()

        try:
            while video.isOpened():
                success, frame = video.read()
                if not success:
                    break

                if frame_number % frame_skip == 0:
                    result = model.predict(
                        frame, conf=conf_threshold, verbose=False
                    )[0]
                    marked_frame = cv2.cvtColor(
                        result.plot(), cv2.COLOR_BGR2RGB
                    )
                    frame_display.image(
                        marked_frame,
                        caption=f"Live Analysis — Frame {frame_number}",
                        width="stretch",
                    )

                    for box in result.boxes:
                        aggregated_counts[model.names[int(box.cls[0])]] += 1
                    analyzed_count += 1

                frame_number += 1
                if total_frames > 0:
                    progress_bar.progress(
                        min(frame_number / total_frames, 1.0),
                        text=f"Processing frame {frame_number} of {total_frames}...",
                    )
        finally:
            video.release()
            Path(video_path).unlink(missing_ok=True)
            progress_bar.empty()

        render_dashboard(
            aggregated_counts,
            source_type="video",
            frames_analyzed=analyzed_count,
        )