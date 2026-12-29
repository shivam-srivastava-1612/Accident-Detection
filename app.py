"""RoadGuard AI — Enhanced Streamlit UI for CCTV Accident Detection."""

from __future__ import annotations

import streamlit as st

from core.inference import load_metrics

st.set_page_config(
    page_icon=":material/emergency:",
    layout="wide",
    initial_sidebar_state="expanded",
)

metrics = load_metrics()
default_optimal = float(metrics["optimal_val_threshold"]) if metrics else 0.50

if "decision_threshold" not in st.session_state:
    st.session_state.decision_threshold = 0.50
if "threshold_preset" not in st.session_state:
    st.session_state.threshold_preset = "Balanced"


def _apply_preset() -> None:
    preset = st.session_state.threshold_preset
    mapping = {
        "High recall": 0.35,
        "Balanced": 0.50,
        "Optimal F1": default_optimal,
        "High precision": 0.65,
    }
    if preset in mapping:
        st.session_state.decision_threshold = float(mapping[preset])


def _sync_preset_on_slider() -> None:
    val = round(float(st.session_state.decision_threshold), 2)
    if val == 0.35:
        st.session_state.threshold_preset = "High recall"
    elif val == 0.50:
        st.session_state.threshold_preset = "Balanced"
    elif val == round(default_optimal, 2):
        st.session_state.threshold_preset = "Optimal F1"
    elif val == 0.65:
        st.session_state.threshold_preset = "High precision"
    else:
        st.session_state.threshold_preset = None


detect_page = st.Page(
    "app_pages/detect.py",
    title="Accident detection",
    icon=":material/radar:",
    default=True,
)
batch_page = st.Page(
    "app_pages/batch.py",
    title="Batch triage",
    icon=":material/photo_library:",
)
performance_page = st.Page(
    "app_pages/performance.py",
    title="Model performance",
    icon=":material/analytics:",
)
explorer_page = st.Page(
    "app_pages/explorer.py",
    title="Dataset & errors",
    icon=":material/manage_search:",
)

nav = st.navigation(
    {
        "Inference": [detect_page, batch_page],
        "Evaluation": [performance_page, explorer_page],
    }
)

with st.sidebar:
    st.markdown("### :material/shield: RoadGuard AI")
    st.caption("CCTV accident detection powered by fine-tuned EfficientNetB0.")

    st.badge("EfficientNetB0 · Best model", icon=":material/verified:", color="green")

    st.subheader("Alert sensitivity", icon=":material/tune:")
    st.segmented_control(
        "Sensitivity preset",
        ["High recall", "Balanced", "Optimal F1", "High precision"],
        key="threshold_preset",
        on_change=_apply_preset,
        label_visibility="collapsed",
        help="Quickly adjust the probability cutoff for flagging an accident.",
    )
    st.slider(
        "Decision threshold",
        min_value=0.10,
        max_value=0.90,
        step=0.01,
        key="decision_threshold",
        on_change=_sync_preset_on_slider,
        format="%.2f",
        help="Frames with P(Accident) ≥ threshold are flagged as accidents.",
    )
    st.caption(
        f"Optimal validation F1 cutoff: **{default_optimal:.2f}**. "
        "Lower values catch more accidents (higher recall); higher values reduce false alarms."
    )

    if metrics:
        test_m = metrics["metrics_at_0_5"]["test"]
        with st.container(border=True):
            st.caption("Exported model snapshot (test @ 0.50)")
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{test_m['accuracy']*100:.1f}%")
            c2.metric("ROC-AUC", f"{test_m['roc_auc']:.3f}")
            st.caption(f"Input: 224×224 RGB · Positive class: Accident")
    else:
        st.warning(
            "Model metrics file not found yet. Run `train_best_model.py` to generate it.",
            title="Training pending",
        )

nav.run()
