"""RoadGuard AI — Streamlit multipage entry point for CCTV accident detection."""

from __future__ import annotations

import streamlit as st

from core.inference import load_joblib_bundle_metadata, load_metrics

st.set_page_config(
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

bundle_meta = load_joblib_bundle_metadata()
metrics = bundle_meta["metrics"] if (bundle_meta and bundle_meta.get("metrics")) else load_metrics()
optimal_threshold = (
    round(float(bundle_meta["optimal_val_threshold"]), 2)
    if bundle_meta
    else (round(float(metrics["optimal_val_threshold"]), 2) if metrics else 0.58)
)

PRESET_THRESHOLDS: dict[str, float] = {
    "High recall": 0.35,
    "Balanced": 0.50,
    "Optimal F1": optimal_threshold,
    "High precision": 0.65,
}

# Initialize shared session state once per session
if "decision_threshold" not in st.session_state:
    st.session_state.decision_threshold = 0.50
if "sensitivity_preset" not in st.session_state:
    st.session_state.sensitivity_preset = "Balanced"


def _apply_preset() -> None:
    chosen = st.session_state.get("sensitivity_preset")
    if chosen in PRESET_THRESHOLDS:
        st.session_state.decision_threshold = float(PRESET_THRESHOLDS[chosen])


def _sync_preset_from_slider() -> None:
    current = round(float(st.session_state.decision_threshold), 2)
    matched = next(
        (name for name, value in PRESET_THRESHOLDS.items() if abs(value - current) < 1e-6),
        None,
    )
    st.session_state.sensitivity_preset = matched


page = st.navigation(
    {
        "Inference": [
            st.Page(
                "app_pages/detect.py",
                title="Accident Detector",
                icon=":material/radar:",
                default=True,
                help=(
                    "Analyze a single CCTV frame for road accidents with live Grad-CAM "
                    "attention heatmaps, risk gauge, and JSON incident report export."
                ),
            ),
            st.Page(
                "app_pages/batch.py",
                title="Batch triage",
                icon=":material/photo_library:",
                help=(
                    "Screen multiple CCTV frames in one vectorized pass, review flagged alerts "
                    "in an editable queue, and export a CSV triage report."
                ),
            ),
        ],
        "Evaluation": [
            st.Page(
                "app_pages/performance.py",
                title="Model performance",
                icon=":material/analytics:",
                help=(
                    "Compare the deployed EfficientNetB0 model against notebook baselines with "
                    "training curves, confusion matrix, ROC/PR curves, and live threshold simulation."
                ),
            ),
            st.Page(
                "app_pages/explorer.py",
                title="Dataset & errors",
                icon=":material/manage_search:",
                help=(
                    "Inspect class balance across train, validation, and test splits and click "
                    "any frame to analyze TP, TN, FP, and FN errors with Grad-CAM."
                ),
            ),
        ],
    },
    position="sidebar",
)

with st.sidebar:
    st.divider(gap="small")
    st.subheader("RoadGuard AI", icon=":material/shield:", anchor=False)
    st.caption("CCTV accident detection powered by fine-tuned EfficientNetB0.")
    st.badge(
        "EfficientNetB0 · Best model",
        icon=":material/verified:",
        color="green",
    )

    st.divider(gap="small")
    st.subheader("Alert sensitivity", icon=":material/tune:", anchor=False)
    st.segmented_control(
        "Sensitivity preset",
        options=list(PRESET_THRESHOLDS.keys()),
        key="sensitivity_preset",
        on_change=_apply_preset,
        wrap=True,
        label_visibility="collapsed",
        width="stretch",
        help="Quick presets for the accident probability cutoff.",
    )
    st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.01,
        key="decision_threshold",
        on_change=_sync_preset_from_slider,
        help=(
            "Frames with predicted accident probability at or above this cutoff "
            "trigger an accident alert."
        ),
    )
    st.caption(
        f"Optimal validation F1 cutoff: **{optimal_threshold:.2f}**. "
        "Lower values catch more accidents (higher recall); higher values reduce false alarms."
    )

    with st.container(border=True):
        st.caption("Exported model snapshot (test @ 0.50)")
        if metrics and "metrics_at_0_5" in metrics and "test" in metrics["metrics_at_0_5"]:
            test_m = metrics["metrics_at_0_5"]["test"]
            m_acc, m_auc = st.columns(2)
            m_acc.metric("Accuracy", f"{test_m['accuracy'] * 100:.1f}%")
            m_auc.metric("ROC-AUC", f"{test_m['roc_auc']:.3f}")
        else:
            st.caption("Metrics unavailable — ensure `models/best_accident_model.joblib` is uploaded.")

        img_w, img_h = bundle_meta["image_size"] if bundle_meta else (224, 224)
        pos_class = bundle_meta["positive_alert_class"] if bundle_meta else "Accident"
        st.caption(f"Input: {img_w}×{img_h} RGB · Positive class: {pos_class}")
        if bundle_meta:
            st.caption(f"Artifact: `{bundle_meta['filename']}` ({bundle_meta['size_mb']:.1f} MB)")

page.run()
