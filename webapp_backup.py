# AgroPilot : SMART CROP RECOMMENDATIONS  —  Modern UI

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from PIL import Image
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# ───────────────────────── Page config ─────────────────────────
st.set_page_config(
    page_title="AgroPilot",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ───────────────────────── Global CSS ─────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&display=swap');

:root{
  --bg:#8b5e3c;          /* page bg */
  --panel:#0f172a;       /* card bg */
  --accent:#22c55e;      /* brand green */
  --accent-2:#10b981;    /* mint */
  --text:#e5e7eb;        /* base text */
  --muted:#94a3b8;       /* muted text */
  --stroke:#1f2937;      /* borders */
}

html, body, [data-testid="stAppViewContainer"] {
  background: radial-gradient(1200px 600px at 50% -10%, #111827 0%, #0b1220 40%, var(--bg) 100%) !important;
  color: var(--text);
  font-family: "Poppins", system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
}

.block-container{
  padding-top: 1.2rem;
  padding-bottom: 3rem;
  max-width: 1200px;
}

.glass {
  background: linear-gradient(180deg, rgba(17,24,39,.70), rgba(10,16,32,.60));
  border: 1px solid var(--stroke);
  border-radius: 16px;
  box-shadow: 0 20px 45px rgba(0,0,0,.35);
  backdrop-filter: blur(6px);
}

.hero {
  padding: 22px 24px;
}
.hero h1 {
  font-weight: 800;
  font-size: clamp(28px, 3.6vw, 46px);
  line-height: 1.1;
  margin: 0 0 8px 0;
  color: #fff;
  text-shadow: 0 10px 40px rgba(0,0,0,.35);
}
.hero p {
  color: var(--muted);
  margin: 8px 0 0 0;
}

.badge {
  display:inline-block;
  padding: 6px 12px;
  border-radius: 999px;
  background: rgba(34,197,94,.15);
  color: #b7f7c9;
  border: 1px solid rgba(34,197,94,.35);
  font-weight:600;
  font-size: 12px;
}

.form-card {
  padding: 22px 20px;
}

.form-card h3{
  margin:0 0 14px 0;
  font-weight:700;
}

label, .stNumberInput label {
  color: var(--muted) !important;
  font-weight: 500;
}

div[data-baseweb="input"] > div{
  background: #0a1424 !important;
  border:1px solid var(--stroke) !important;
  border-radius: 12px !important;
}
div[data-baseweb="input"] input{
  color: var(--text) !important;
}

.stButton > button{
  background: linear-gradient(180deg, var(--accent), var(--accent-2));
  border: none !important;
  color: #041014 !important;
  font-weight: 700 !important;
  border-radius: 12px !important;
  padding: .7rem 1.1rem !important;
  width: 100%;
  transition: transform .06s ease, filter .2s ease;
}
.stButton > button:hover { filter: brightness(1.06); transform: translateY(-1px); }

.result-card{
  padding: 22px 22px;
}
.result-title{
  font-size: clamp(20px, 2.6vw, 32px);
  font-weight: 800;
  margin: 0 0 6px 0;
}
.result-pill{
  display:inline-block;
  padding: 10px 18px;
  border-radius: 999px;
  background: #e6ffed;
  color: #052914;
  border: 1px solid #b7f7c9;
  font-weight: 700;
  letter-spacing: .3px;
}

.chips { margin-top: 8px; }
.chips .chip{
  display:inline-block;
  padding: 6px 10px;
  margin: 6px 8px 0 0;
  border-radius: 10px;
  background: #0a1424;
  border: 1px solid var(--stroke);
  color: var(--muted);
  font-size: 12px;
}

/* Hide Streamlit chrome */
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
header{visibility:hidden;}
[data-testid="stStatusWidget"]{display:none !important;}
.viewerBadge_link__1S137, .viewerBadge_container__1QSob { display: none !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ───────────────────────── Data & model (cached) ─────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv("Crop_recommendation.csv")

@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    X = df[['N','P','K','temperature','humidity','ph','rainfall']]
    y = df['label']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=42)
    model = RandomForestClassifier(n_estimators=20, random_state=5)
    model.fit(Xtr, ytr)
    acc = metrics.accuracy_score(yte, model.predict(Xte))
    return model, acc

df = load_data()
model, test_acc = train_model(df)

# ───────────────────────── Hero section ─────────────────────────
left, right = st.columns([7,5])

with left:
    st.markdown(
        """
        <div class="glass hero">
            <span class="badge">AgroPilot</span>
            <h1>Smart Crop Recommendations</h1>
            <p>Enter your field conditions and get an instant, data-driven crop suggestion
            tuned to soil nutrients, climate and rainfall.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with right:
    if os.path.exists("crop.jpg"):
        st.image(Image.open("crop.jpg"), use_column_width=True, caption=None)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ───────────────────────── Form + Result layout ─────────────────────────
form_col, result_col = st.columns([6,6])

with form_col:
    st.markdown('<div class="glass form-card">', unsafe_allow_html=True)
    st.markdown("### Enter Crop Details")

    with st.form("predict_form", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            n  = st.number_input("Nitrogen (N)", min_value=0.0, max_value=140.0, value=0.0, step=0.1)
            t  = st.number_input("Temperature (°C)", min_value=0.0, max_value=51.0, value=0.0, step=0.1)
            ph = st.number_input("pH Level", min_value=0.0, max_value=14.0, value=0.0, step=0.1)
        with c2:
            p  = st.number_input("Phosphorus (P)", min_value=0.0, max_value=145.0, value=0.0, step=0.1)
            h  = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
            r  = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=0.0, step=0.1)
        with c3:
            k  = st.number_input("Potassium (K)", min_value=0.0, max_value=205.0, value=0.0, step=0.1)
            st.markdown("<div style='height:2.25rem'></div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("Predict")
    st.markdown('</div>', unsafe_allow_html=True)

with result_col:
    st.markdown('<div class="glass result-card">', unsafe_allow_html=True)
    

    if "last_pred" not in st.session_state:
        st.session_state.last_pred = None

    if submitted:
        arr = np.array([n, p, k, t, h, ph, r]).reshape(1, -1)
        if np.isnan(arr).any() or np.allclose(arr, 0):
            st.error("Please fill realistic values before predicting.")
        else:
            pred = model.predict(arr)[0]
            st.session_state.last_pred = pred

    if st.session_state.last_pred is not None:
        st.markdown('<div class="result-title">Recommended Crop</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-pill">🌾 {st.session_state.last_pred}</div>', unsafe_allow_html=True)

        st.markdown('<div class="chips">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <span class="chip">N: {n}</span>
            <span class="chip">P: {p}</span>
            <span class="chip">K: {k}</span>
            <span class="chip">Temp: {t}°C</span>
            <span class="chip">Humidity: {h}%</span>
            <span class="chip">pH: {ph}</span>
            <span class="chip">Rainfall: {r} mm</span>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("Why this crop? (explainability hint)"):
            st.write(
                "This suggestion balances soil nutrients (N-P-K), climate (temperature & humidity), "
                "acidity (pH) and rainfall patterns seen in the training data for similar conditions."
            )

    st.markdown('</div>', unsafe_allow_html=True)

# (Optional) Save/Reload model once to keep parity with your files
try:
    with open("RF.pkl", "wb") as f:
        pickle.dump(model, f)
except Exception:
    pass