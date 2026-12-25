from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(
    page_title="PowerPlant AI — Energy Output Studio",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
            color: #0f172a;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .stButton > button, .stDownloadButton > button {
            background-color: #0f766e;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: #115e59;
            color: #ffffff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.pt"
SCALER_PATH = BASE_DIR / "scaler_X.joblib"
DATA_PATH = BASE_DIR / "powerplant_data.csv"
FEATURE_COLS = ["AT", "V", "AP", "RH"]


class PowerPlantANN(nn.Module):
    def __init__(self, in_features: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model = PowerPlantANN(len(FEATURE_COLS))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return scaler, model


@st.cache_data
def load_sample_data():
    return pd.read_csv(DATA_PATH)


st.title("PowerPlant AI — Net Hourly Energy Output (PE) Studio")
st.caption("PyTorch ANN Regressor with train-fitted StandardScaler for single-point and batch MW forecasting.")

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error("Missing best_model.pt or scaler_X.joblib in the project folder.")
    st.stop()

scaler, model = load_artifacts()
df = load_sample_data()

tab_single, tab_batch = st.tabs(["Single Operating Point", "Batch CSV Forecast"])

with tab_single:
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        at = st.slider("Ambient Temperature — AT (°C)", 1.0, 40.0, 19.6, 0.1)
        v = st.slider("Exhaust Vacuum — V (cm Hg)", 25.0, 85.0, 54.3, 0.1)
        ap = st.slider("Ambient Pressure — AP (mbar)", 990.0, 1035.0, 1013.3, 0.1)
        rh = st.slider("Relative Humidity — RH (%)", 25.0, 100.0, 73.3, 0.1)

    sample = pd.DataFrame([{"AT": at, "V": v, "AP": ap, "RH": rh}])[FEATURE_COLS]
    scaled = scaler.transform(sample)
    with torch.no_grad():
        pred_mw = float(model(torch.tensor(scaled, dtype=torch.float32)).item())

    with c2:
        st.metric("Predicted Power Output (PE)", f"{pred_mw:.2f} MW")
        st.metric("Dataset Mean PE", f"{df['PE'].mean():.2f} MW", delta=f"{pred_mw - df['PE'].mean():+.2f} MW vs avg")
        st.subheader("Actual PE Distribution Reference")
        bins = pd.cut(df["PE"], bins=15)
hist = (
    bins.value_counts()
    .sort_index()
    .rename_axis("PE_Range_MW")
    .reset_index(name="Count")
)
hist["PE_Range_MW"] = hist["PE_Range_MW"].apply(lambda iv: f"{iv.left:.0f}–{iv.right:.0f}")
st.bar_chart(hist.set_index("PE_Range_MW"))

with tab_batch:
    st.caption(f"Upload a CSV containing columns: {', '.join(FEATURE_COLS)}")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [col for col in FEATURE_COLS if col not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            scaled_batch = scaler.transform(batch_df[FEATURE_COLS])
            with torch.no_grad():
                preds = model(torch.tensor(scaled_batch, dtype=torch.float32)).numpy().ravel()
            out = batch_df.copy()
            out["Predicted_PE_MW"] = preds.round(3)
            st.table(out.head(25))
            st.download_button(
                "Download Forecast CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="powerplant_forecasts.csv",
                mime="text/csv",
            )
