
import os
import pickle
import shutil
import warnings
import json
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import streamlit as st

from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "Crop_recommendation_cleaned.csv"
ORIGINAL_DATASET = BASE_DIR / "Crop_recommendation.csv"
HISTORY_FILE = BASE_DIR / "prediction_history.csv"
MODEL_FILE = BASE_DIR / "RF.pkl"
BANNER_FILE = BASE_DIR / "farmer_banner.png"

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

st.set_page_config(
    page_title="Smart Agriculture | Smart Agriculture",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PREMIUM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Bengali:wght@400;500;600;700;800&display=swap');

:root {
    --green: #16834a;
    --dark: #10452f;
    --light: #eaf6ee;
    --text: #173326;
}

html, body, [data-testid="stAppViewContainer"] {
    background: #f4f8f5;
    color: var(--text);
    font-family: Inter, 'Noto Sans Bengali', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b3d2a, #12623d);
}

[data-testid="stSidebar"] * {
    color: #f3fff6 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 10px;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #105c37, #16834a);
    border-radius: 22px;
    padding: 30px;
    color: white;
    min-height: 240px;
    box-shadow: 0 12px 30px rgba(16,92,55,.13);
}

.hero h1 {
    color: white;
    font-size: clamp(27px, 3vw, 42px);
    font-weight: 800;
    line-height: 1.3;
}

.hero p {
    color: #e5f5e9;
    font-size: 16px;
    line-height: 1.8;
}

.eyebrow {
    background: #ffffff25;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}

.metric-card {
    background: white;
    border: 1px solid #dcebe0;
    border-radius: 17px;
    padding: 19px;
    box-shadow: 0 7px 22px rgba(21,70,42,.05);
    min-height: 105px;
}

.metric-label {
    color: #648071;
    font-size: 13px;
}

.metric-value {
    color: #105c37;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.panel {
    background: white;
    border: 1px solid #dcebe0;
    border-radius: 17px;
    padding: 20px;
    margin-bottom: 14px;
}

.result-card {
    background: linear-gradient(135deg, #eaf7ef, #ffffff);
    border: 1px solid #c9e6d2;
    border-radius: 17px;
    padding: 22px;
}

.result-name {
    color: #105c37;
    font-size: 30px;
    font-weight: 800;
}

.stButton > button,
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #16834a, #22a45f);
    color: white !important;
    border: none;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #105c37;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background: white;
    padding: 14px;
    border: 1px solid #dcebe0;
    border-radius: 14px;
}

h1, h2, h3 {
    color: #173326;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LANGUAGE
# =====================================================

if "language" not in st.session_state:
    st.session_state.language = "English"

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None

if "top_predictions" not in st.session_state:
    st.session_state.top_predictions = []

if "last_values" not in st.session_state:
    st.session_state.last_values = None

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("# 🌾 Smart Agriculture")
    st.caption("SMART AGRICULTURE PLATFORM")
    st.divider()

    language = st.selectbox(
        "Language / ভাষা",
        ["English", "বাংলা"],
        index=0 if st.session_state.language == "English" else 1
    )
    st.session_state.language = language
    BN = language == "বাংলা"

    menu = st.radio(
        "Navigation / মেনু",
        [
            "Dashboard",
            "Crop Prediction",
            "Live Weather",
            "Soil Health",
            "Analytics",
            "Prediction History",
            "Admin Panel"
        ],
        format_func=lambda x: {
            "Dashboard": "🏠 Dashboard",
            "Crop Prediction": "🌱 Crop Prediction",
            "Live Weather": "🌦️ Live Weather",
            "Soil Health": "🧪 Soil Health",
            "Analytics": "📊 Analytics",
            "Prediction History": "📜 Prediction History",
            "Admin Panel": "🔐 Admin Panel"
        }[x]
    )

    st.divider()
    st.caption("Smart Agriculture • Machine Learning")
    st.caption("Smart Farming for a Better Future")

# =====================================================
# DATASET LOADING
# =====================================================

@st.cache_data(show_spinner=False)
def load_dataset(path, modified):
    return pd.read_csv(path)

if not DATASET_FILE.exists():
    if ORIGINAL_DATASET.exists():
        st.warning(
            "Cleaned dataset not found. Using original dataset."
        )
        ACTIVE_DATASET = ORIGINAL_DATASET
    else:
        st.error(
            "Dataset not found. Please check your CSV files."
        )
        st.stop()
else:
    ACTIVE_DATASET = DATASET_FILE

try:
    df = load_dataset(
        str(ACTIVE_DATASET),
        ACTIVE_DATASET.stat().st_mtime
    )

    required = FEATURES + ["label"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df.drop_duplicates().reset_index(drop=True)

    if df.empty:
        st.error("Dataset is empty.")
        st.stop()

except Exception as exc:
    st.error(f"Dataset loading error: {exc}")
    st.stop()

# =====================================================
# MACHINE LEARNING
# =====================================================

@st.cache_resource(show_spinner=False)
def train_models(data):
    X = data[FEATURES]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                probability=True,
                random_state=42
            ))
        ])
    }

    trained = {}
    results = {}
    predictions = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)

        trained[name] = clf
        predictions[name] = pred

        results[name] = {
            "Accuracy": metrics.accuracy_score(y_test, pred),
            "Precision": metrics.precision_score(
                y_test, pred,
                average="weighted",
                zero_division=0
            ),
            "Recall": metrics.recall_score(
                y_test, pred,
                average="weighted",
                zero_division=0
            ),
            "F1-Score": metrics.f1_score(
                y_test, pred,
                average="weighted",
                zero_division=0
            )
        }

    return (
        trained,
        pd.DataFrame(results).T,
        X_test,
        y_test,
        predictions
    )

with st.spinner("Training machine learning models..."):
    try:
        all_models, comparison_df, X_test, y_test, predictions = train_models(df)
        model = all_models["Random Forest"]
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        st.stop()

accuracy = comparison_df.loc["Random Forest", "Accuracy"]

try:
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
except Exception:
    pass

# =====================================================
# HELPER FUNCTIONS
# =====================================================

CROP_BN = {
    "rice": "ধান",
    "maize": "ভুট্টা",
    "chickpea": "ছোলা",
    "kidneybeans": "রাজমা",
    "pigeonpeas": "অড়হর",
    "mothbeans": "মথ ডাল",
    "mungbean": "মুগ ডাল",
    "blackgram": "মাষকলাই",
    "lentil": "মসুর ডাল",
    "pomegranate": "ডালিম",
    "banana": "কলা",
    "mango": "আম",
    "grapes": "আঙুর",
    "watermelon": "তরমুজ",
    "muskmelon": "খরমুজ",
    "apple": "আপেল",
    "orange": "কমলা",
    "papaya": "পেঁপে",
    "coconut": "নারিকেল",
    "cotton": "তুলা",
    "jute": "পাট",
    "coffee": "কফি"
}

def crop_name(crop):
    crop = str(crop).lower()
    return CROP_BN.get(crop, crop.title()) if BN else crop.title()

def save_history(row):
    history = pd.DataFrame([row])
    history.to_csv(
        HISTORY_FILE,
        mode="a",
        header=not HISTORY_FILE.exists(),
        index=False
    )

def soil_status(ph, n, p, k):
    findings = []

    if ph < 5.5:
        findings.append(
            "Soil is acidic. Consider a soil test and local advice."
            if not BN else
            "মাটি অম্লীয় হতে পারে। মাটি পরীক্ষা ও স্থানীয় পরামর্শ নিন।"
        )
    elif ph > 7.5:
        findings.append(
            "Soil is alkaline. Check nutrient availability."
            if not BN else
            "মাটি ক্ষারীয় হতে পারে। পুষ্টি উপাদানের প্রাপ্যতা পরীক্ষা করুন।"
        )
    else:
        findings.append(
            "pH is within a commonly suitable range for many crops."
            if not BN else
            "pH অনেক ফসলের জন্য সাধারণ উপযোগী সীমায় রয়েছে।"
        )

    if n < 40:
        findings.append("Nitrogen level is relatively low." if not BN else "নাইট্রোজেন তুলনামূলক কম।")
    if p < 20:
        findings.append("Phosphorus level is relatively low." if not BN else "ফসফরাস তুলনামূলক কম।")
    if k < 20:
        findings.append("Potassium level is relatively low." if not BN else "পটাশিয়াম তুলনামূলক কম।")

    if len(findings) == 1:
        findings.append(
            "Check nutrient levels with a laboratory soil test."
            if not BN else
            "ল্যাবরেটরিতে মাটি পরীক্ষা করে পুষ্টির মাত্রা নিশ্চিত করুন।"
        )

    return findings

# =====================================================
# DASHBOARD HERO
# =====================================================

def show_hero():
    left, right = st.columns([1.5, 1], gap="large")

    with left:
        title = (
            "স্মার্ট কৃষি: মেশিন লার্নিং দিয়ে ফসল নির্বাচন"
            if BN else
            "Smart Agriculture: Grow Smarter with AI"
        )
        subtitle = (
            "মাটি ও আবহাওয়ার তথ্য বিশ্লেষণ করে আপনার জমির জন্য উপযুক্ত ফসল খুঁজুন।"
            if BN else
            "Discover suitable crops for your field using soil and climate data."
        )

        st.markdown(
            f"""
            <div class="hero">
                <span class="eyebrow">🌱 SMART AGRICULTURE PROJECT</span>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:
        if BANNER_FILE.exists():
            st.image(
                str(BANNER_FILE),
                use_container_width=True
            )
        else:
            st.markdown(
                """
                <div class="hero" style="height:240px;text-align:center">
                    <div style="font-size:65px">🌾🚜🌱</div>
                    <h3 style="color:white">Smart Farming</h3>
                    <p>Technology for Agriculture</p>
                </div>
                """,
                unsafe_allow_html=True
            )

# =====================================================
# DASHBOARD PAGE
# =====================================================

if menu == "Dashboard":
    st.title("🌾 Smart Agriculture Dashboard" if not BN else "🌾 এগ্রোপাইলট ড্যাশবোর্ড")

    show_hero()
    st.write("")

    a, b, c, d = st.columns(4)

    with a:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Random Forest Accuracy</div>
            <div class="metric-value">{accuracy*100:.2f}%</div>
            </div>""",
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Dataset Samples</div>
            <div class="metric-value">{len(df):,}</div>
            </div>""",
            unsafe_allow_html=True
        )

    with c:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Crop Classes</div>
            <div class="metric-value">{df['label'].nunique()}</div>
            </div>""",
            unsafe_allow_html=True
        )

    with d:
        total_history = 0
        if HISTORY_FILE.exists():
            try:
                total_history = len(pd.read_csv(HISTORY_FILE))
            except Exception:
                pass

        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-label">Total Predictions</div>
            <div class="metric-value">{total_history:,}</div>
            </div>""",
            unsafe_allow_html=True
        )

    st.write("")
    st.subheader("📊 Algorithm Performance Comparison")

    display_comparison = comparison_df.copy() * 100
    display_comparison = display_comparison.round(2)
    st.dataframe(display_comparison, use_container_width=True)

    st.bar_chart(comparison_df)

    st.subheader("🌱 Crop Distribution")
    st.bar_chart(df["label"].value_counts())

    st.info(
        "Use the sidebar to explore Crop Prediction, Weather, Soil Health and Admin features."
        if not BN else
        "Crop Prediction, Weather, Soil Health ও Admin ফিচার দেখতে বাম পাশের মেনু ব্যবহার করুন।"
    )

# =====================================================
# CROP PREDICTION PAGE
# =====================================================

elif menu == "Crop Prediction":
    st.title("🌱 Smart Crop Recommendation" if not BN else "🌱 স্মার্ট ফসল সুপারিশ")

    st.write(
        "Enter your field's soil and climate measurements."
        if not BN else
        "আপনার জমির মাটি ও আবহাওয়ার তথ্য দিন।"
    )

    form_col, result_col = st.columns([1.1, 0.9], gap="large")

    with form_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)

        with st.form("crop_form"):
            st.subheader("🧪 Soil & Climate Inputs")

            c1, c2 = st.columns(2)

            with c1:
                n = st.number_input("Nitrogen (N)", 0.0, 140.0, 90.0)
                p = st.number_input("Phosphorus (P)", 0.0, 145.0, 42.0)
                k = st.number_input("Potassium (K)", 0.0, 205.0, 43.0)
                temp = st.number_input("Temperature (°C)", 0.0, 51.0, 20.8)

            with c2:
                humidity = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
                ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
                rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 202.9)

            submitted = st.form_submit_button(
                "🌾 Recommend Crop",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        values = pd.DataFrame(
            [[n, p, k, temp, humidity, ph, rainfall]],
            columns=FEATURES
        )

        if not np.isfinite(values.to_numpy()).all():
            st.error("Please enter valid numeric values.")
        else:
            prediction = model.predict(values)[0]
            probabilities = model.predict_proba(values)[0]
            classes = model.classes_

            top_indices = np.argsort(probabilities)[::-1][:3]

            top_predictions = [
                (str(classes[i]), float(probabilities[i]) * 100)
                for i in top_indices
            ]

            st.session_state.last_pred = prediction
            st.session_state.top_predictions = top_predictions
            st.session_state.last_values = values.copy()

            row = {
                "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "N": n,
                "P": p,
                "K": k,
                "Temperature": temp,
                "Humidity": humidity,
                "pH": ph,
                "Rainfall": rainfall,
                "Recommended_Crop": str(prediction)
            }

            try:
                save_history(row)
            except Exception as exc:
                st.warning(f"History save failed: {exc}")

    with result_col:
        st.subheader("🎯 Prediction Result")

        if st.session_state.last_pred is not None:
            crop = crop_name(st.session_state.last_pred)

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="metric-label">Recommended Crop</div>
                    <div class="result-name">🌾 {crop}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(f"Recommended crop: {crop}")

            st.subheader("🏆 Top 3 Crop Suggestions")

            for i, (crop, score) in enumerate(
                st.session_state.top_predictions,
                start=1
            ):
                st.markdown(f"**{i}. {crop_name(crop)}**")
                st.progress(
                    min(score / 100, 1.0),
                    text=f"Model score: {score:.2f}%"
                )

            st.caption(
                "Model probability scores are estimates, not guarantees of farming success."
            )
        else:
            st.info("Submit the field values to see a crop recommendation.")

    if st.session_state.last_pred is not None:
        st.divider()
        st.subheader("🤖 Why this crop?")
        st.write(
            "The model analyzed Nitrogen, Phosphorus, Potassium, temperature, humidity, soil pH and rainfall to generate this recommendation."
        )
        st.caption(
            "Model scores are not a guarantee of crop yield. Consider local conditions and agricultural advice."
        )

# =====================================================
# LIVE WEATHER PAGE
# =====================================================

elif menu == "Live Weather":
    st.title("🌦️ Live Weather & 7-Day Forecast")

    st.write(
        "Get current weather and a seven-day forecast for a city."
        if not BN else
        "শহরের বর্তমান আবহাওয়া ও আগামী ৭ দিনের পূর্বাভাস দেখুন।"
    )

    city = st.text_input(
        "Enter City Name / শহরের নাম",
        value="Dhaka"
    )

    if st.button("🌤️ Get Weather", type="primary"):
        try:
            geo_params = urlencode({
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json"
            })

            geo_url = (
                "https://geocoding-api.open-meteo.com/v1/search?"
                + geo_params
            )

            with urlopen(geo_url, timeout=20) as response:
                geo = json.loads(response.read().decode("utf-8"))

            places = geo.get("results", [])

            if not places:
                st.error("City not found. Try another spelling.")
            else:
                place = places[0]

                params = urlencode({
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum",
                    "timezone": "auto",
                    "forecast_days": 7
                })

                weather_url = (
                    "https://api.open-meteo.com/v1/forecast?"
                    + params
                )

                with urlopen(weather_url, timeout=20) as response:
                    weather = json.loads(response.read().decode("utf-8"))

                current = weather.get("current", {})

                st.subheader(
                    f"📍 {place.get('name')}, {place.get('country', '')}"
                )

                a, b, c, d = st.columns(4)

                a.metric(
                    "Temperature",
                    f"{current.get('temperature_2m', '—')} °C"
                )
                b.metric(
                    "Humidity",
                    f"{current.get('relative_humidity_2m', '—')}%"
                )
                c.metric(
                    "Rainfall",
                    f"{current.get('precipitation', '—')} mm"
                )
                d.metric(
                    "Wind Speed",
                    f"{current.get('wind_speed_10m', '—')} km/h"
                )

                daily = weather.get("daily", {})

                forecast = pd.DataFrame({
                    "Date": daily.get("time", []),
                    "Max Temperature °C": daily.get("temperature_2m_max", []),
                    "Min Temperature °C": daily.get("temperature_2m_min", []),
                    "Rain Probability %": daily.get("precipitation_probability_max", []),
                    "Rainfall mm": daily.get("precipitation_sum", [])
                })

                st.subheader("📅 7-Day Forecast")
                st.dataframe(
                    forecast,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Weather provider: Open-Meteo. Forecasts can change."
                )

        except Exception as exc:
            st.error(
                f"Weather service unavailable. Check internet connection. Details: {exc}"
            )

# =====================================================
# SOIL HEALTH PAGE
# =====================================================

elif menu == "Soil Health":
    st.title("🧪 Soil Health Analysis")

    st.write(
        "Enter soil nutrient and pH values for a basic educational assessment."
    )

    with st.form("soil_form"):
        c1, c2 = st.columns(2)

        with c1:
            soil_n = st.number_input("Nitrogen (N)", 0.0, 140.0, 50.0)
            soil_p = st.number_input("Phosphorus (P)", 0.0, 145.0, 30.0)

        with c2:
            soil_k = st.number_input("Potassium (K)", 0.0, 205.0, 30.0)
            soil_ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)

        soil_submit = st.form_submit_button("Analyze Soil")

    if soil_submit:
        st.subheader("Soil Assessment")

        for finding in soil_status(soil_ph, soil_n, soil_p, soil_k):
            st.info("🌱 " + finding)

        st.warning(
            "This is a basic screening based on entered values, not a laboratory soil test. Confirm fertilizer decisions with a local soil test and agricultural expert."
        )

# =====================================================
# ANALYTICS PAGE
# =====================================================

elif menu == "Analytics":
    st.title("📊 Agriculture Analytics")

    st.subheader("Algorithm Performance")

    st.dataframe(
        (comparison_df * 100).round(2),
        use_container_width=True
    )

    st.bar_chart(comparison_df)

    st.subheader("🌾 Crop Distribution")
    st.bar_chart(df["label"].value_counts())

    st.subheader("📈 Feature Statistics")
    st.dataframe(
        df[FEATURES].describe().round(2),
        use_container_width=True
    )

    st.subheader("🎯 Random Forest Confusion Matrix")

    cm = metrics.confusion_matrix(
        y_test,
        predictions["Random Forest"],
        labels=model.classes_
    )

    cm_df = pd.DataFrame(
        cm,
        index=model.classes_,
        columns=model.classes_
    )

    st.dataframe(cm_df, use_container_width=True)

    st.subheader("🌿 Feature Importance")

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.bar_chart(
        importance.set_index("Feature")
    )

# =====================================================
# PREDICTION HISTORY PAGE
# =====================================================

elif menu == "Prediction History":
    st.title("📜 Prediction History")

    if HISTORY_FILE.exists():
        try:
            history = pd.read_csv(HISTORY_FILE)

            if not history.empty:
                st.metric("Total Predictions", len(history))

                st.dataframe(
                    history.iloc[::-1].head(100),
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = history.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    "⬇️ Download History CSV",
                    data=csv_data,
                    file_name="prediction_history.csv",
                    mime="text/csv"
                )
            else:
                st.info("No prediction history yet.")

        except Exception as exc:
            st.error(f"History error: {exc}")
    else:
        st.info("No prediction history yet.")

# =====================================================
# ADMIN PANEL
# =====================================================

elif menu == "Admin Panel":
    st.title("🔐 Admin Control Center")

    st.write(
        "Sign in with the administrator password configured by the project owner."
    )

    try:
        admin_password = st.secrets["ADMIN_PASSWORD"]
    except Exception:
        admin_password = None

    if not admin_password:
        st.warning(
            'Admin password not configured. Create .streamlit/secrets.toml and add ADMIN_PASSWORD = "your-private-password".'
        )
        st.stop()

    if not st.session_state.admin_authenticated:
        entered = st.text_input(
            "Admin Password",
            type="password"
        )

        if st.button("🔐 Login", type="primary"):
            if entered == admin_password:
                st.session_state.admin_authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password.")

        st.stop()

    st.success("Admin access granted.")

    if st.button("Logout"):
        st.session_state.admin_authenticated = False
        st.rerun()

    st.divider()
    st.subheader("📁 Dataset Management")

    st.metric("Dataset Rows", len(df))
    st.metric("Crop Classes", df["label"].nunique())

    st.dataframe(
        df.head(30),
        use_container_width=True
    )

    st.download_button(
        "Download Active Dataset",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="smartagriculture_dataset.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload replacement dataset CSV",
        type=["csv"]
    )

    if uploaded is not None:
        try:
            candidate = pd.read_csv(uploaded)
            required = FEATURES + ["label"]
            missing = [c for c in required if c not in candidate.columns]

            if missing:
                st.error(
                    "Missing columns: " + ", ".join(missing)
                )
            else:
                st.write("Uploaded dataset preview:")
                st.dataframe(candidate.head(10))

                confirm = st.checkbox(
                    "I checked this dataset and want to replace the active dataset."
                )

                if confirm and st.button("Replace Active Dataset"):
                    target = DATASET_FILE

                    if target.exists():
                        backup = BASE_DIR / "Crop_recommendation_cleaned.backup.csv"

                        if not backup.exists():
                            shutil.copy2(target, backup)

                    uploaded.seek(0)
                    candidate.to_csv(target, index=False)

                    st.cache_data.clear()
                    st.cache_resource.clear()

                    st.success(
                        "Dataset replaced. Restart the app to use the new dataset."
                    )

        except Exception as exc:
            st.error(f"Dataset upload error: {exc}")

    st.divider()
    st.subheader("📊 Prediction Monitoring")

    if HISTORY_FILE.exists():
        try:
            admin_history = pd.read_csv(HISTORY_FILE)

            st.metric(
                "Total Predictions",
                len(admin_history)
            )

            st.dataframe(
                admin_history.tail(50).iloc[::-1],
                use_container_width=True
            )

            st.download_button(
                "Download Prediction Records",
                data=admin_history.to_csv(index=False).encode("utf-8-sig"),
                file_name="prediction_history.csv",
                mime="text/csv"
            )

        except Exception as exc:
            st.error(f"Monitoring error: {exc}")
    else:
        st.info("No prediction records available.")

    st.caption(
        "For a publicly hosted application, configure strong credentials and hosting-level access controls."
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#648071;padding:20px">
        🌾 Smart Agriculture | Smart Agriculture & Machine Learning
        <br>
        Growing a Smarter Agricultural Future
    </div>
    """,
    unsafe_allow_html=True
)
