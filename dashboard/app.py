import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import json
import os
import sys
from pathlib import Path

import requests

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INFERENCE_API_URL = os.getenv("INFERENCE_API_URL")
INFERENCE_API_KEY = os.getenv("INFERENCE_API_KEY")
SAMPLE_FILE = PROJECT_ROOT / "sample_traffic.csv"

PASTEL = {
    # These are intentionally darker than the surrounding pastels so chart
    # labels and values remain legible on both the dashboard and exports.
    "ink": "#292541",
    "muted": "#4F4A6E",
    "lavender": "#DCD6F7",
    "blue": "#A8D8EA",
    "mint": "#BDE0D2",
    "peach": "#FFD6BA",
    "rose": "#F7B2C4",
    "panel": "#FFFEFC",
    "grid": "#E9E5F3",
}


def style_chart(fig, ax) -> None:
    """Apply the same soft, readable visual treatment to Matplotlib charts."""
    fig.patch.set_facecolor(PASTEL["panel"])
    ax.set_facecolor(PASTEL["panel"])
    ax.tick_params(axis="both", colors=PASTEL["muted"], labelsize=11)
    ax.xaxis.label.set_color(PASTEL["ink"])
    ax.yaxis.label.set_color(PASTEL["ink"])
    ax.title.set_color(PASTEL["ink"])
    ax.xaxis.label.set_fontweight("semibold")
    ax.yaxis.label.set_fontweight("semibold")
    ax.title.set_fontweight("semibold")
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_color(PASTEL["muted"])
        label.set_fontweight("medium")
    for spine in ax.spines.values():
        spine.set_color(PASTEL["grid"])


@st.cache_data(ttl=30, show_spinner=False)
def get_api_health() -> dict | None:
    """Read API readiness without making the dashboard unavailable when it is offline."""
    try:
        response = requests.get(f"{INFERENCE_API_URL}/health", timeout=2)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def api_headers() -> dict[str, str]:
    """Supply API credentials only when the deployment enables them."""
    return {"X-API-Key": INFERENCE_API_KEY} if INFERENCE_API_KEY else {}


def run_inference(name: str, content: bytes) -> tuple[pd.DataFrame, dict]:
    """Send traffic to the API when one is configured, otherwise use the saved model directly."""
    if INFERENCE_API_URL:
        response = requests.post(
            f"{INFERENCE_API_URL}/predict",
            files={"file": (name, content, "text/csv")},
            headers=api_headers(),
            timeout=120,
        )
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ValueError(detail)
        body = response.json()
        return pd.DataFrame(body["predictions"]), body["quality"]

    from src.inference.predict import inspect_upload, predict_dataframe

    dataframe = pd.read_csv(io.BytesIO(content))
    return predict_dataframe(dataframe), inspect_upload(dataframe)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Network Anomaly Detection",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    :root {
        color-scheme: light;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
        background-color: #fffaf7 !important;
        color: #3e3b5c !important;
    }

    .stApp {
        background:
            radial-gradient(circle at top right, #e6f4ff 0, transparent 30%),
            radial-gradient(circle at top left, #f4ecff 0, transparent 28%),
            #fffaf7;
        color: #3e3b5c;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, label, .stMarkdown {
        color: #3e3b5c;
    }

    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background: #f5f0ff !important;
        color: #3e3b5c !important;
        border-right: 1px solid #e7dff1;
    }

    [data-testid="stToolbar"], [data-testid="stDecoration"] {
        background: transparent !important;
    }

    h1 {
        font-weight: 800;
        letter-spacing: -0.03em;
    }

    h2, h3 {
        font-weight: 700;
        margin-top: 1.3rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid #e7dff1;
        border-radius: 18px;
        padding: 1rem 1.1rem;
        box-shadow: 0 8px 24px rgba(106, 89, 140, 0.08);
    }

    div[data-testid="stMetricLabel"] p {
        color: #716c8a;
        font-size: 0.9rem;
    }

    div[data-testid="stMetricValue"] {
        color: #574f7d;
        font-weight: 750;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.75);
        border: 1px dashed #c8bae7;
        border-radius: 16px;
        padding: 0.75rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #fffefc !important;
        border: 1px dashed #c8bae7 !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #eee8fb !important;
        color: #574f7d !important;
        border: 1px solid #d9cdea !important;
    }

    .stButton > button, .stDownloadButton > button {
        background: #8d7cc0;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        font-weight: 650;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #7564a8;
        color: white;
        border: none;
    }

    input, textarea, [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
        background-color: #fffefc !important;
        color: #3e3b5c !important;
        border-color: #d9cdea !important;
    }

    [data-baseweb="select"] *, [data-testid="stFileUploader"] *,
    [data-testid="stDataFrame"] *, [data-testid="stAlert"] * {
        color: #3e3b5c;
    }

    [data-baseweb="tab-list"] {
        background-color: #f5f0ff;
        border-radius: 12px;
        padding: 0.25rem;
    }

    button[data-baseweb="tab"] {
        color: #716c8a !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: #ffffff !important;
        color: #574f7d !important;
        border-radius: 9px;
    }

    [data-testid="stDataFrame"], [data-testid="stAlert"],
    [data-testid="stExpander"] {
        background: #fffefc;
        border: 1px solid #e7dff1;
        border-radius: 14px;
        overflow: hidden;
    }

    hr {
        border-color: #e7dff1;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.title("🤖 AI Network Anomaly Detection")

st.markdown(
    "Autoencoder-based network anomaly detection and model evaluation"
)

st.divider()


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    processed_dir = PROJECT_ROOT / "data" / "processed"

    y_test = np.load(processed_dir / "y_test.npy")

    y_pred = np.load(processed_dir / "y_pred.npy")

    reconstruction_error = np.load(
        processed_dir / "reconstruction_error.npy"
    )

    normal_reconstruction_error = np.load(
        processed_dir / "normal_reconstruction_error.npy"
    )

    threshold_config = json.loads(
        (processed_dir / "threshold.json").read_text(encoding="utf-8")
    )
    metadata_path = processed_dir / "model_metadata.json"
    model_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    baseline_path = processed_dir / "isolation_forest_baseline.json"
    baseline_results = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.exists()
        else None
    )

    return (
        y_test,
        y_pred,
        reconstruction_error,
        normal_reconstruction_error,
        threshold_config,
        model_metadata,
        baseline_results
    )


try:

    (
        y_test,
        y_pred,
        reconstruction_error,
        normal_reconstruction_error,
        threshold_config,
        model_metadata,
        baseline_results
    ) = load_data()

except Exception as e:

    st.error(
        "Could not load the processed data. "
        "Make sure model.py has been executed first."
    )

    st.exception(e)

    st.stop()


# ============================================================
# CALCULATE METRICS
# ============================================================

total_samples = len(y_test)

normal_samples = np.sum(y_pred == 0)

anomalies_detected = np.sum(y_pred == 1)

anomaly_rate = (
    anomalies_detected / total_samples
) * 100


accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# THRESHOLD
# ============================================================

threshold = float(threshold_config["threshold"])
selection_method = threshold_config.get("selection_method", "saved training configuration")


with st.sidebar:
    st.header("Model Status")
    if not INFERENCE_API_URL:
        st.success("Model ready")
    elif get_api_health():
        st.success("Inference API connected")
    else:
        st.warning("Inference API offline")
        st.caption("Start it with: uvicorn api.main:app --reload --port 8000")
    st.caption("Saved artifacts are loaded; uploads never retrain the model.")
    st.metric("Input Features", model_metadata.get("feature_count", "—"))
    st.metric("Production Threshold", f"{threshold:.6f}")
    st.caption(
        f"Threshold: {selection_method.replace('_', ' ')}"
    )
    if model_metadata.get("created_at_utc"):
        st.caption(f"Trained: {model_metadata['created_at_utc'][:10]}")


# ============================================================
# DETECTION OVERVIEW
# ============================================================

st.header("📊 Detection Overview")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Samples",
        f"{total_samples:,}"
    )


with col2:

    st.metric(
        "Normal Samples",
        f"{normal_samples:,}"
    )


with col3:

    st.metric(
        "Anomalies Detected",
        f"{anomalies_detected:,}"
    )


with col4:

    st.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )


st.divider()


# ============================================================
# NEW DATA DETECTION
# ============================================================

st.header("🔍 Detect New Network Traffic")
st.caption(
    "Upload a UNSW-NB15-style CSV. The saved encoder, scaler, model, and production threshold are used; no retraining occurs."
)
uploaded_file = st.file_uploader("Upload network traffic CSV", type="csv")
sample_column, download_column, _ = st.columns([1, 1, 2])
if sample_column.button("Try sample traffic", width="stretch"):
    st.session_state.use_sample = True
download_column.download_button(
    "Download sample CSV", SAMPLE_FILE.read_bytes(), "sample_traffic.csv", "text/csv", width="stretch"
)

if uploaded_file is not None:
    traffic = (uploaded_file.name, uploaded_file.getvalue())
elif st.session_state.get("use_sample"):
    traffic = (SAMPLE_FILE.name, SAMPLE_FILE.read_bytes())
else:
    traffic = None

if traffic is not None:
    try:
        with st.spinner("Checking traffic..."):
            results, quality = run_inference(*traffic)
        uploaded_anomalies = int(results["prediction"].sum())
        uploaded_total = len(results)
        uploaded_normal = uploaded_total - uploaded_anomalies
        metric_1, metric_2, metric_3, metric_4 = st.columns(4)
        metric_1.metric("Uploaded Samples", f"{uploaded_total:,}")
        metric_2.metric("Normal", f"{uploaded_normal:,}")
        metric_3.metric("Anomalies", f"{uploaded_anomalies:,}")
        metric_4.metric("Anomaly Rate", f"{uploaded_anomalies / uploaded_total * 100:.2f}%")
        if quality["status"] == "ready":
            st.success("Data quality check passed. Uploaded traffic is aligned with the training schema.")
        else:
            st.warning("Data quality check needs attention. Review drift details before acting on results.")
        with st.expander("Data Quality & Drift Report"):
            st.json(quality)
        st.dataframe(results, width="stretch", hide_index=True)
        st.download_button(
            "Download Predictions",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="network_anomaly_predictions.csv",
            mime="text/csv",
        )
    except (ValueError, FileNotFoundError, pd.errors.ParserError, requests.RequestException) as error:
        st.error(f"Could not process the uploaded CSV: {error}")
    except Exception as error:
        st.error("Unexpected inference error. Check that the saved model artifacts match the uploaded schema.")
        st.exception(error)


st.divider()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.header("🎯 Model Performance")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )


with col2:

    st.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )


with col3:

    st.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )


with col4:

    st.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )


if baseline_results is not None:
    st.subheader("Unsupervised Baseline Comparison")
    baseline_metrics = baseline_results["test_metrics"]
    comparison_df = pd.DataFrame(
        [
            {
                "Model": "Dense Autoencoder",
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
            },
            {
                "Model": "Isolation Forest",
                "Accuracy": baseline_metrics["accuracy"],
                "Precision": baseline_metrics["precision"],
                "Recall": baseline_metrics["recall"],
                "F1 Score": baseline_metrics["f1"],
            },
        ]
    )
    st.dataframe(
        comparison_df.style.format(
            {"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1 Score": "{:.2%}"}
        ),
        width="stretch",
        hide_index=True,
    )


st.divider()


# ============================================================
# NORMAL VS ANOMALY DISTRIBUTION
# ============================================================

st.header("📈 Normal vs Anomaly Distribution")

col1, col2 = st.columns(2)


# ------------------------------------------------------------
# Prediction Distribution
# ------------------------------------------------------------

with col1:

    prediction_counts = [
        normal_samples,
        anomalies_detected
    ]

    labels = [
        "Normal",
        "Anomaly"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        labels,
        prediction_counts,
        color=[PASTEL["mint"], PASTEL["rose"]],
        edgecolor="#FFFFFF",
        linewidth=1.5,
    )

    ax.set_title(
        "Prediction Distribution",
        fontsize=16
    )

    ax.set_ylabel(
        "Number of Samples"
    )

    ax.grid(
        axis="y",
        color=PASTEL["grid"],
        alpha=0.8
    )
    style_chart(fig, ax)

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------

with col2:

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="PuBu"
    )

    ax.set_title(
        "Confusion Matrix",
        fontsize=16
    )

    ax.set_xlabel(
        "Predicted"
    )

    ax.set_ylabel(
        "Actual"
    )

    ax.set_xticks(
        [0, 1]
    )

    ax.set_yticks(
        [0, 1]
    )

    ax.set_xticklabels(
        ["Normal", "Anomaly"]
    )

    ax.set_yticklabels(
        ["Normal", "Anomaly"]
    )

    # Add numbers inside matrix
    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            # Light text on the dark cells prevents high counts from fading
            # into the heatmap while retaining the dark text on light cells.
            text_color = "#FFFFFF" if cm[i, j] > cm.max() / 2 else PASTEL["ink"]
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=text_color
            )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )
    style_chart(fig, ax)
    colorbar.ax.tick_params(colors=PASTEL["muted"], labelsize=11)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("medium")

    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)


st.divider()


# ============================================================
# RECONSTRUCTION ERROR
# ============================================================

st.header("📉 Reconstruction Error Analysis")

st.markdown(
    """
    The autoencoder learns the reconstruction pattern of normal
    network traffic. Samples with reconstruction error above the
    selected threshold are classified as anomalies.
    """
)


# ------------------------------------------------------------
# Reconstruction Error Plot
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(14, 5)
)

sample_indices = np.arange(
    len(reconstruction_error)
)

ax.plot(
    sample_indices,
    reconstruction_error,
    linestyle="none",
    marker=".",
    markersize=1.5,
    alpha=0.5,
    color="#5B9DB8"
)

ax.axhline(
    threshold,
    linestyle="--",
    linewidth=2,
    color="#C2476A",
    label=f"Threshold = {threshold:.6f}"
)

ax.set_title(
    "Reconstruction Error Across Test Samples",
    fontsize=16
)

ax.set_xlabel(
    "Sample Index"
)

ax.set_ylabel(
    "Reconstruction Error (log scale)"
)
ax.set_yscale("log")

ax.legend()

ax.grid(
    color=PASTEL["grid"],
    alpha=0.8
)
style_chart(fig, ax)

st.pyplot(
    fig,
    width = "stretch"
)

plt.close(fig)


# ============================================================
# ERROR DISTRIBUTION
# ============================================================

st.subheader("Reconstruction Error Distribution")

fig, ax = plt.subplots(
    figsize=(14, 5)
)

ax.hist(
    reconstruction_error,
    bins=np.geomspace(max(reconstruction_error.min(), 1e-6), reconstruction_error.max(), 100),
    color=PASTEL["mint"],
    edgecolor="#FFFFFF",
    linewidth=0.4
)

ax.axvline(
    threshold,
    linestyle="--",
    linewidth=2,
    color="#C2476A",
    label=f"Threshold = {threshold:.6f}"
)

ax.set_title(
    "Distribution of Reconstruction Errors"
)

ax.set_xlabel(
    "Reconstruction Error (log scale)"
)
ax.set_xscale("log")

ax.set_ylabel(
    "Frequency"
)

ax.legend()

ax.grid(
    axis="y",
    color=PASTEL["grid"],
    alpha=0.8
)
style_chart(fig, ax)

st.pyplot(
    fig,
    width="stretch"
)

plt.close(fig)


st.divider()


# ============================================================
# THRESHOLD INFORMATION
# ============================================================

st.header("⚙️ Anomaly Detection Threshold")

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Chosen By",
        "Best F1" if "f1" in selection_method else selection_method.replace("_", " ").title()
    )


with col2:

    st.metric(
        "Anomaly Threshold",
        f"{threshold:.6f}"
    )


with col3:

    st.metric(
        "Normal Training Errors",
        f"{len(normal_reconstruction_error):,}"
    )


st.info(
    f"""
    The anomaly threshold was selected using
    **{selection_method.replace('_', ' ')}**.

    Any test sample with reconstruction error greater than
    **{threshold:.6f}** is classified as an anomaly.
    """
)


st.divider()


# ============================================================
# DETECTION SUMMARY
# ============================================================

st.header("📋 Detection Summary")


summary_df = pd.DataFrame(
    {
        "Metric": [
            "Total Samples",
            "Normal Samples",
            "Anomalies Detected",
            "Anomaly Rate",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        "Value": [
            f"{total_samples:,}",
            f"{normal_samples:,}",
            f"{anomalies_detected:,}",
            f"{anomaly_rate:.2f}%",
            f"{threshold:.6f}",
            f"{accuracy:.4f}",
            f"{precision:.4f}",
            f"{recall:.4f}",
            f"{f1:.4f}"
        ]
    }
)


st.dataframe(
    summary_df,
    width="stretch",
    hide_index=True
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

st.header("📑 Classification Report")

report_df = pd.DataFrame(
    {
        "Class": [
            "Normal (0)",
            "Anomaly (1)"
        ],

        "Precision": [
            precision_score(
                y_test,
                y_pred,
                pos_label=0,
                zero_division=0
            ),
            precision_score(
                y_test,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ],

        "Recall": [
            recall_score(
                y_test,
                y_pred,
                pos_label=0,
                zero_division=0
            ),
            recall_score(
                y_test,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ],

        "F1 Score": [
            f1_score(
                y_test,
                y_pred,
                pos_label=0,
                zero_division=0
            ),
            f1_score(
                y_test,
                y_pred,
                pos_label=1,
                zero_division=0
            )
        ]
    }
)


# Format decimal values
formatted_report = report_df.copy()

for column in [
    "Precision",
    "Recall",
    "F1 Score"
]:

    formatted_report[column] = formatted_report[
        column
    ].map(
        lambda x: f"{x:.4f}"
    )


st.dataframe(
    formatted_report,
    width="stretch",
    hide_index=True
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Network Anomaly Detection | "
    "Autoencoder-based unsupervised anomaly detection"
)
