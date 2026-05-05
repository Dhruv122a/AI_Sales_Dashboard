import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import time
import speech_recognition as sr
from streamlit_lottie import st_lottie

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from xgboost import XGBRegressor

# ---------- PAGE ----------
st.set_page_config(page_title="AI Sales Dashboard", layout="wide")

# ---------- PROFESSIONAL CSS ----------
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">

<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#020617,#0f172a);
    color:#e2e8f0;
}

.title {
    text-align:center;
    font-size:42px;
    font-weight:800;
    margin-bottom:10px;
}

.card {
    background: rgba(255,255,255,0.06);
    padding:20px;
    border-radius:14px;
    margin-bottom:20px;
    backdrop-filter: blur(12px);
    border:1px solid rgba(255,255,255,0.1);
    transition:0.3s;
}
.card:hover {
    transform:translateY(-4px);
}

.metric-box {
    background:rgba(255,255,255,0.08);
    padding:15px;
    border-radius:10px;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.markdown('<div class="title"><i class="fa-solid fa-chart-line"></i> AI Sales Intelligence Dashboard</div>', unsafe_allow_html=True)

# ---------- LOTTIE ----------
def load_lottie(url):
    try:
        return requests.get(url).json()
    except:
        return None

avatar = load_lottie("https://assets9.lottiefiles.com/packages/lf20_kyu7xb1v.json")
loading = load_lottie("https://assets10.lottiefiles.com/packages/lf20_usmfx6bp.json")
empty = load_lottie("https://assets7.lottiefiles.com/packages/lf20_qp1q7mct.json")

# ---------- SIDEBAR ----------
st.sidebar.markdown("### <i class='fa-solid fa-robot'></i> AI Assistant", unsafe_allow_html=True)

if avatar:
    st_lottie(avatar, height=120)

query = st.sidebar.text_input("Ask AI")

# ---------- VOICE ----------
if "listening" not in st.session_state:
    st.session_state.listening = False

def listen():
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.sidebar.info("Listening...")
            audio = r.listen(source, timeout=5, phrase_time_limit=5)
        return r.recognize_google(audio)
    except:
        return ""

if st.sidebar.button("🎤 Speak"):
    st.session_state.listening = True

if st.session_state.listening:
    if st.sidebar.button("Cancel"):
        st.session_state.listening = False

if st.session_state.listening:
    voice = listen()
    st.session_state.listening = False

    if voice:
        query = voice
        st.sidebar.success(voice)

# ---------- AI RESPONSE ----------
def ai_response(q, df=None):
    q = q.lower()

    if "what is accuracy" in q:
        return "In machine learning, accuracy is a metric that measures the proportion of correct predictions made by a model out of the total predictions."
    elif "sales prediction" in q:
        return "Improve sales using pricing, ads, and conversion optimization."
    elif "forecast" in q:
        return "Forecast predicts future trends using historical data."
    else:
        return "Ask about model, forecast, or business insights."

# ---------- SPEAK ----------
def speak(text):
    js = f"""
    <script>
    var msg = new SpeechSynthesisUtterance("{text}");
    window.speechSynthesis.speak(msg);
    </script>
    """
    st.components.v1.html(js)

# ---------- CHATBOT ----------
if query:
    response = ai_response(query)

    box = st.sidebar.empty()
    text = ""

    for ch in response:
        text += ch
        box.success(text)
        time.sleep(0.02)

    speak(response)

# ---------- FILE UPLOAD ----------
st.sidebar.markdown("### <i class='fa-solid fa-database'></i> Data Upload", unsafe_allow_html=True)

files = st.sidebar.file_uploader("Upload CSV", type=["csv"], accept_multiple_files=True)

datasets = {}
if files:
    for f in files:
        try:
            df = pd.read_csv(f)
            if not df.empty:
                datasets[f.name] = df
        except:
            pass

selected_dataset = None
if datasets:
    selected_dataset = st.sidebar.selectbox("Select Dataset", list(datasets.keys()))

# ---------- EMPTY ----------
if not selected_dataset:
    st.markdown("<div class='card'><h3 style='text-align:center'>Upload dataset to begin</h3></div>", unsafe_allow_html=True)
    if empty:
        st_lottie(empty, height=250)

# ---------- MAIN ----------
if selected_dataset:

    df = datasets[selected_dataset].copy()
    df = df.dropna()

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.markdown("</div>", unsafe_allow_html=True)

    date_col = None
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col])
            date_col = col
            break

    target = st.selectbox("Select Target", df.select_dtypes(include=np.number).columns)

    y = df[target]
    X = df.drop(columns=[target])

    if date_col in X.columns:
        X = X.drop(columns=[date_col])

    X = pd.get_dummies(X, drop_first=True)

    selector = SelectKBest(f_regression, k=min(5, X.shape[1]))
    X_new = selector.fit_transform(X, y)
    X = pd.DataFrame(X_new)

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Model Training")

    if loading:
        st_lottie(loading, height=150)

    model = XGBRegressor()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)

    st.markdown(f"<div class='metric-box'><h2>R² Score</h2><h3>{round(r2,3)}</h3></div>", unsafe_allow_html=True)

    st.plotly_chart(px.scatter(x=y_test, y=preds))

    if date_col:
        df = df.sort_values(by=date_col)

        future = pd.date_range(df[date_col].max(), periods=20)

        growth = df[target].pct_change().mean()
        last = df[target].iloc[-1]

        future_vals = [last*(1+growth)**i for i in range(20)]

        fig = px.line(df, x=date_col, y=target)
        fig.add_scatter(x=future, y=future_vals)

        st.plotly_chart(fig)

    st.markdown("</div>", unsafe_allow_html=True)