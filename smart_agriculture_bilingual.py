# Smart Agriculture: Crop Recommendation Using Machine Learning
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Smart Agriculture | Crop Recommendation",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Language selector
if "language" not in st.session_state:
    st.session_state.language = "English"

top_left, top_right = st.columns([5, 1])
with top_left:
    st.markdown("## 🌾 Smart Agriculture")
with top_right:
    language_choice = st.selectbox(
        "Language / ভাষা",
        ["English", "বাংলা"],
        index=0 if st.session_state.language == "English" else 1,
        key="language_selector",
    )
    st.session_state.language = language_choice

BN = language_choice == "বাংলা"

TEXT = {
    "title": "স্মার্ট কৃষি: মেশিন লার্নিং ব্যবহার করে ফসল সুপারিশ" if BN else "Smart Agriculture: Crop Recommendation Using Machine Learning",
    "subtitle": "মাটির পুষ্টি ও আবহাওয়ার তথ্য দিয়ে আপনার জমির জন্য উপযুক্ত ফসল খুঁজুন।" if BN else "Find a suitable crop for your field using soil nutrients and climate conditions.",
    "details": "ফসলের জন্য প্রয়োজনীয় তথ্য দিন" if BN else "Enter Crop Details",
    "nitrogen": "নাইট্রোজেন (N)" if BN else "Nitrogen (N)",
    "phosphorus": "ফসফরাস (P)" if BN else "Phosphorus (P)",
    "potassium": "পটাশিয়াম (K)" if BN else "Potassium (K)",
    "temperature": "তাপমাত্রা (°C)" if BN else "Temperature (°C)",
    "humidity": "আর্দ্রতা (%)" if BN else "Humidity (%)",
    "ph": "মাটির pH মান" if BN else "Soil pH Level",
    "rainfall": "বৃষ্টিপাত (মিমি)" if BN else "Rainfall (mm)",
    "predict": "ফসলের পরামর্শ দেখুন" if BN else "Recommend Crop",
    "result": "প্রস্তাবিত ফসল" if BN else "Recommended Crop",
    "empty": "সঠিক ফল পেতে জমির তথ্যগুলো পূরণ করুন।" if BN else "Enter field values to get a crop recommendation.",
    "invalid": "অনুগ্রহ করে শূন্যের পরিবর্তে জমির বাস্তবসম্মত তথ্য দিন।" if BN else "Please enter realistic field values instead of all zeros.",
    "why": "এই ফসলটি কেন সুপারিশ করা হয়েছে?" if BN else "Why this crop?",
    "why_text": "এই সুপারিশটি প্রশিক্ষণ ডেটাসেটে থাকা একই ধরনের মাটির পুষ্টি (N-P-K), তাপমাত্রা, আর্দ্রতা, pH এবং বৃষ্টিপাতের ধরন বিশ্লেষণ করে তৈরি।" if BN else "This recommendation is based on similar soil nutrient (N-P-K), temperature, humidity, pH and rainfall patterns in the training dataset.",
    "accuracy": "মডেলের পরীক্ষামূলক নির্ভুলতা" if BN else "Model Test Accuracy",
    "dataset": "ডেটাসেটের মোট নমুনা" if BN else "Dataset Samples",
    "about": "প্রকল্প পরিচিতি" if BN else "About the Project",
    "about_text": "এই প্রকল্পে Random Forest Classification অ্যালগরিদম ব্যবহার করে মাটি ও আবহাওয়ার বৈশিষ্ট্যের ভিত্তিতে সম্ভাব্য ফসল সুপারিশ করা হয়।" if BN else "This project uses a Random Forest Classification algorithm to recommend a suitable crop based on soil and weather features.",
    "footer": "শিক্ষামূলক প্রকল্প | Machine Learning" if BN else "Academic Project | Machine Learning",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Bengali:wght@400;500;600;700;800&display=swap');
:root { --green:#16834a; --deep:#105c37; --mint:#eaf7ef; --ink:#173326; }
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#f5fbf6 0%,#edf7ef 55%,#e3f2e7 100%);
    color:var(--ink);
    font-family:'Inter','Noto Sans Bengali',sans-serif;
}
[data-testid="stAppViewContainer"] .main { background:transparent; }
.block-container { max-width:1180px; padding-top:1.5rem; padding-bottom:2.5rem; }
h1,h2,h3,p,label,button,div { font-family:'Inter','Noto Sans Bengali',sans-serif; }
.hero {
    background:linear-gradient(120deg,#105c37,#16834a);
    border-radius:22px; padding:30px 32px; color:white;
    box-shadow:0 14px 35px rgba(16,92,55,.16);
    min-height:220px;
}
.hero h1 { color:white; font-size:clamp(27px,3.5vw,42px); font-weight:800; line-height:1.25; margin:.5rem 0; }
.hero p { color:#e5f5e9; font-size:16px; line-height:1.7; }
.eyebrow { display:inline-block; padding:6px 12px; border-radius:30px; background:#ffffff20; color:#fff; font-size:12px; font-weight:700; }
.panel {
    background:#fff; border:1px solid #dcebe0; border-radius:20px;
    padding:22px; box-shadow:0 8px 25px rgba(21,70,42,.06);
}
.metric {
    background:white; border:1px solid #dcebe0; border-radius:16px;
    padding:16px 18px; box-shadow:0 6px 18px rgba(21,70,42,.04);
}
.metric-label { color:#648071; font-size:13px; }
.metric-value { color:#105c37; font-size:25px; font-weight:800; margin-top:4px; }
.stButton>button, [data-testid="stFormSubmitButton"] button {
    background:linear-gradient(90deg,#16834a,#22a45f); color:white !important;
    border:0; border-radius:12px; min-height:48px; font-weight:700; width:100%;
}
.stButton>button:hover, [data-testid="stFormSubmitButton"] button:hover { background:#105c37; color:white !important; }
div[data-baseweb="input"]>div, div[data-baseweb="select"]>div {
    border-radius:10px; border-color:#cfe2d4; background:#fbfefb;
}
[data-testid="stNumberInput"] label { color:#365b46 !important; font-weight:600; }
.result {
    background:linear-gradient(135deg,#eaf7ef,#f8fcf9);
    border:1px solid #c9e6d2; border-radius:16px; padding:20px;
}
.result-name { color:#105c37; font-size:30px; font-weight:800; text-transform:capitalize; }
footer {visibility:hidden;} #MainMenu {visibility:hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv("Crop_recommendation.csv")

@st.cache_resource(show_spinner=False)
def train_model(data):
    features = data[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
    target = data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.30, random_state=42
    )
    classifier = RandomForestClassifier(n_estimators=20, random_state=5)
    classifier.fit(X_train, y_train)
    accuracy = metrics.accuracy_score(y_test, classifier.predict(X_test))
    return classifier, accuracy

try:
    df = load_data()
    model, test_accuracy = train_model(df)
except Exception as exc:
    st.error(f"Could not load the dataset or train the model: {exc}")
    st.stop()

st.markdown(
    f"""
    <div class="hero">
      <span class="eyebrow">🌱 {('স্মার্ট কৃষি প্রকল্প' if BN else 'SMART AGRICULTURE PROJECT')}</span>
      <h1>{TEXT['title']}</h1>
      <p>{TEXT['subtitle']}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
metric1, metric2 = st.columns(2)
with metric1:
    st.markdown(
        f'<div class="metric"><div class="metric-label">{TEXT["accuracy"]}</div>'
        f'<div class="metric-value">{test_accuracy * 100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
with metric2:
    st.markdown(
        f'<div class="metric"><div class="metric-label">{TEXT["dataset"]}</div>'
        f'<div class="metric-value">{len(df):,}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
form_col, result_col = st.columns([1.12, 0.88], gap="large")

with form_col:
    st.markdown(f'<div class="panel"><h3>{TEXT["details"]}</h3>', unsafe_allow_html=True)
    with st.form("crop_prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            n = st.number_input(TEXT["nitrogen"], min_value=0.0, max_value=140.0, value=90.0, step=0.1)
            p = st.number_input(TEXT["phosphorus"], min_value=0.0, max_value=145.0, value=42.0, step=0.1)
            k = st.number_input(TEXT["potassium"], min_value=0.0, max_value=205.0, value=43.0, step=0.1)
            t = st.number_input(TEXT["temperature"], min_value=0.0, max_value=51.0, value=20.8, step=0.1)
        with col2:
            h = st.number_input(TEXT["humidity"], min_value=0.0, max_value=100.0, value=82.0, step=0.1)
            ph = st.number_input(TEXT["ph"], min_value=0.0, max_value=14.0, value=6.5, step=0.1)
            r = st.number_input(TEXT["rainfall"], min_value=0.0, max_value=500.0, value=202.9, step=0.1)
        submitted = st.form_submit_button(TEXT["predict"], use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with result_col:
    st.markdown(f'<div class="panel"><h3>{TEXT["result"]}</h3>', unsafe_allow_html=True)
    if "last_pred" not in st.session_state:
        st.session_state.last_pred = None
    if submitted:
        values = np.array([n, p, k, t, h, ph, r], dtype=float).reshape(1, -1)
        if np.isnan(values).any() or np.allclose(values, 0):
            st.error(TEXT["invalid"])
        else:
            st.session_state.last_pred = model.predict(values)[0]
            st.session_state.last_values = [n, p, k, t, h, ph, r]

    if st.session_state.last_pred is not None:
        crop = str(st.session_state.last_pred)
        st.markdown(
            f'<div class="result"><div class="metric-label">{TEXT["result"]}</div>'
            f'<div class="result-name">🌾 {crop}</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.success(f"{'আপনার জমির জন্য সম্ভাব্য উপযুক্ত ফসল' if BN else 'A suitable crop based on the supplied field conditions'}: {crop.title()}")
        with st.expander(TEXT["why"]):
            st.write(TEXT["why_text"])
    else:
        st.info(TEXT["empty"])
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
with st.expander(TEXT["about"]):
    st.write(TEXT["about_text"])
    st.caption("Algorithms / অ্যালগরিদম: Random Forest Classifier")
    st.caption("Input features: N, P, K, Temperature, Humidity, pH, Rainfall")

st.markdown(
    f"<div style='text-align:center;color:#648071;padding:20px 0 4px 0;'>"
    f"🌾 {TEXT['footer']}</div>",
    unsafe_allow_html=True,
)

# Keep the trained model file in sync with the app's model.
try:
    with open("RF.pkl", "wb") as model_file:
        pickle.dump(model, model_file)
except Exception:
    pass
