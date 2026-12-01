import glob
import os
import random
import sys
import torch
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.inference_utils import (
    MODEL_KEYS,
    SAMPLE_DIRS,
    generate_visualizations,
    get_slider_config,
    load_calibrated_thresholds,
    load_category_models,
    run_single_inference,
    safe_load_pil_image,
)

st.set_page_config(
    page_title="Multi-Domain Industrial QC Inspection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .status-pass {
        background-color: #145A32;
        color: #D4EFDF;
        padding: 14px;
        border-radius: 8px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
        border: 1px solid #27AE60;
    }
    .status-defect {
        background-color: #7B241C;
        color: #FADBD8;
        padding: 14px;
        border-radius: 8px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
        border: 1px solid #E74C3C;
    }
</style>
""",
    unsafe_allow_html=True,
)

CATEGORY_LABELS = {
    "bottle": "Bottle (Pharmaceutical Container - Aligned)",
    "tile": "Tile (Ceramic Marble - Stochastic Texture)",
    "screw": "Screw (Metal Fastener - Rotated Hardware)",
}


@st.cache_resource
def _cached_models(category: str, device_str: str):
    return load_category_models(category, device_str=device_str)


@st.cache_data
def _cached_thresholds():
    return load_calibrated_thresholds()


def main():
    st.title("Industrial Visual Quality Inspection AI (AOI Workstation)")
    st.caption("COMP6826001 Deep Learning | Unsupervised One-Class Anomaly Detection on MVTec AD")

    st.sidebar.header("Konfigurasi Lini Produksi")
    device_choice = "cuda" if torch.cuda.is_available() else "cpu"
    st.sidebar.info(f"Hardware Engine: **{device_choice.upper()}**")

    selected_category = st.sidebar.selectbox(
        "Kategori Komponen Industri",
        ["bottle", "tile", "screw"],
        format_func=lambda k: CATEGORY_LABELS[k],
    )

    models, notices = _cached_models(selected_category, device_choice)
    for note in notices:
        st.sidebar.warning(note)

    if not models:
        st.error(f"Checkpoint model untuk kategori '{selected_category}' tidak ditemukan di data/checkpoints/.")
        st.stop()

    selected_model_name = st.sidebar.selectbox("Arsitektur Inspeksi", list(models.keys()))
    active_model = models[selected_model_name]
    model_key = MODEL_KEYS[selected_model_name]

    thresholds = _cached_thresholds()
    calibrated_val = float(thresholds.get(selected_category, {}).get(model_key, 1.5))
    slider_min, slider_max, slider_step = get_slider_config(model_key, calibrated_val)

    st.sidebar.subheader("Decision Threshold (tau*)")
    threshold = st.sidebar.slider(
        "Ambang Batas Cacat (tau)",
        min_value=slider_min,
        max_value=slider_max,
        value=min(max(calibrated_val, slider_min), slider_max),
        step=slider_step,
        format="%.4f" if model_key == "cae" else "%.2f",
        help="Dikalibrasi dari persentil ke-95 data validasi nominal (val_nominal, Seed 42).",
    )
    st.sidebar.caption(f"Rekomendasi tau* (95th pct): **{calibrated_val:.4f}**")

    # 1. Input Feed
    st.subheader(f"1. Input Inspection Feed: {selected_category.upper()}")
    feed_mode = st.radio("Pilih Sumber Citra:", ["Simulate Conveyor Belt", "Upload Citra Manual"], horizontal=True)

    samples_dir = SAMPLE_DIRS[selected_category]
    sample_img_pil = None
    sample_name = ""
    ground_truth_label = ""
    img_warning = ""

    if feed_mode == "Simulate Conveyor Belt":
        good_files = sorted(glob.glob(os.path.join(samples_dir, "good", "*.png")))
        defect_files = sorted(
            f for f in glob.glob(os.path.join(samples_dir, "*", "*.png"))
            if os.path.basename(os.path.dirname(f)) != "good"
        )

        c1, c2, c3 = st.columns([1, 1, 1.5])
        with c1:
            if st.button("Ambil Sampel NORMAL", use_container_width=True) and good_files:
                st.session_state[f"chosen_{selected_category}"] = random.choice(good_files)
        with c2:
            if st.button("Ambil Sampel CACAT", use_container_width=True) and defect_files:
                st.session_state[f"chosen_{selected_category}"] = random.choice(defect_files)
        with c3:
            if st.button("Acak Normal / Cacat", use_container_width=True) and (good_files or defect_files):
                st.session_state[f"chosen_{selected_category}"] = random.choice(good_files + defect_files)

        active_path = st.session_state.get(
            f"chosen_{selected_category}", good_files[0] if good_files else None
        )
        if active_path and os.path.exists(active_path):
            try:
                sample_img_pil, _, _, img_warning = safe_load_pil_image(active_path)
                sample_name = os.path.basename(active_path)
                ground_truth_label = os.path.basename(os.path.dirname(active_path))
                st.info(f"Produk Diuji: `{sample_name}` | Label Asli: **{ground_truth_label.upper()}**")
            except ValueError as exc:
                st.error(str(exc))
    else:
        uploaded_file = st.file_uploader(
            f"Unggah foto {selected_category} (PNG / JPG / JPEG):", type=["png", "jpg", "jpeg"]
        )
        if uploaded_file is not None:
            try:
                sample_img_pil, _, _, img_warning = safe_load_pil_image(uploaded_file)
                sample_name = uploaded_file.name
                ground_truth_label = "MANUAL UPLOAD"
            except ValueError as exc:
                st.error(f"Gagal membaca gambar: {exc}")

    if img_warning:
        st.caption(f"Catatan Preprocessing: {img_warning}")

    # 2. Analytics & Decision
    if sample_img_pil is not None:
        st.markdown("---")
        st.subheader("2. Real-Time Inspection Analytics")

        result = run_single_inference(active_model, model_key, sample_img_pil, device_str=device_choice)
        anomaly_score = result["score"]
        latency_ms = result["latency_ms"]
        amap_np = result["anomaly_map"]
        is_defective = anomaly_score > threshold

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Anomaly Score", f"{anomaly_score:.4f}")
        with m2:
            st.metric("Cutoff Threshold (tau)", f"{threshold:.4f}")
        with m3:
            st.metric("Inference Latency", f"{latency_ms:.1f} ms")
        with m4:
            st.metric("Ground Truth", ground_truth_label.upper())

        if is_defective:
            st.markdown(
                f'<div class="status-defect">REJECT — DEFECT DETECTED (Score: {anomaly_score:.4f} &gt; {threshold:.4f})</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-pass">PASS — NOMINAL PRODUCT (Score: {anomaly_score:.4f} &le; {threshold:.4f})</div>',
                unsafe_allow_html=True,
            )

        st.write("")
        if amap_np is not None:
            heatmap, annotated = generate_visualizations(sample_img_pil, amap_np, threshold)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"**1. Original {selected_category.capitalize()}**")
                st.caption("Input kamera lini produksi (224x224 RGB).")
                st.image(sample_img_pil.resize((224, 224)), use_container_width=True)
            with col2:
                st.markdown("**2. Thermal Anomaly Heatmap**")
                st.caption("Peta jarak Gaussian-smoothed (sigma=4, 33x33).")
                st.image(heatmap, use_container_width=True)
            with col3:
                st.markdown("**3. Spatial Defect Boundary**")
                st.caption("Kontur merah pada area piksel di atas tau.")
                st.image(annotated, use_container_width=True)
        else:
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"**1. Original {selected_category.capitalize()}**")
                st.image(sample_img_pil.resize((224, 224)), use_container_width=True)
            with col2:
                st.info(
                    "**Global-Only Classical Baseline (One-Class SVM):**\n\n"
                    "Model ini menggunakan vektor Global Average Pooling (512 dimensi) dari ResNet-18, "
                    "sehingga hanya menghasilkan keputusan PASS/REJECT tingkat gambar dan tidak "
                    "memiliki peta panas (heatmap) lokalisasi piksel. Gunakan **PatchCore**, **PaDiM**, "
                    "atau **CAE** untuk melihat posisi cacat secara spasial."
                )


if __name__ == "__main__":
    main()
