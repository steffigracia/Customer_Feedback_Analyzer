import re
from pathlib import Path
import joblib
import streamlit as st



st.set_page_config(page_title="Sentiment Studio", page_icon="💬", layout="wide")
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "sentiment_model.pkl"
VECTORIZER_PATH = BASE / "sentiment_vectorizer.pkl"

def preprocess(text):
     text = text.lower()
     text = re.sub(r'[^a-z\s]', ' ', text)
     text = re.sub(r'\s+',' ',text).strip()
     return text

@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'DM Sans', sans-serif;}
.stApp {background:#f5f7fb;}
[data-testid="stSidebar"] {background:#111827;}
[data-testid="stSidebar"] * {color:#eef2ff !important;}
.hero {padding:30px 34px;border-radius:22px;background:linear-gradient(120deg,#172554,#4338ca,#7c3aed);color:white;margin-bottom:24px;}
.hero h1 {color:white;font-size:2.2rem;margin:5px 0;}
.hero p {color:#e0e7ff;margin:0;}
.panel {background:white;border:1px solid #e7eaf2;border-radius:18px;padding:22px;box-shadow:0 5px 18px #0f172a0a;}
.muted {color:#64748b;font-size:.92rem;}
.result {border-radius:18px;padding:22px;margin-top:14px;}
.positive {background:#ecfdf5;border:1px solid #a7f3d0;}
.negative {background:#fff1f2;border:1px solid #fecdd3;}
.result h2 {margin:5px 0;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 💬 Sentiment Studio")
    st.caption("Customer feedback intelligence")
    st.divider()
    st.markdown("### About")
    st.write("An NLP application that classifies customer reviews as Positive or Negative.")
    st.markdown("### Workflow")
    st.write("1. Enter a review\n2. Clean the text\n3. Convert text into numeric features\n4. Predict sentiment")
    st.divider()
    st.caption("Python · Scikit-learn · Streamlit")

st.markdown("""
<div class="hero">
<div style="color:#c7d2fe;font-size:.75rem;font-weight:700;letter-spacing:2px;">AI / NLP PROJECT</div>
<h1>Understand how customers feel.</h1>
<p>Analyse customer feedback instantly with your machine-learning sentiment model.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
    st.warning("Model files are missing. Run your training script after adding the two joblib.dump() lines shown in README.md.")
    st.stop()

try:
    model, vectorizer = load_artifacts()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

left, right = st.columns([1.25, .75], gap="large")
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### ✍️ Analyse a customer review")
    st.markdown('<p class="muted">Type or paste a review below.</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button("😊 Positive example", use_container_width=True):
        st.session_state.review = "The product is amazing and delivery was very fast."
    if c2.button("😞 Negative example", use_container_width=True):
        st.session_state.review = "I am disappointed with the poor quality of this product."
    review = st.text_area("Customer review", key="review", height=150,
                          placeholder="Example: The product quality is excellent...")
    analyse = st.button("✨ Analyse sentiment", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if analyse:
        if not review.strip():
            st.info("Please enter a customer review.")
        else:
            cleaned = preprocess(review)
            if not cleaned:
                st.info("Please enter readable English words.")
            else:
                features = vectorizer.transform([cleaned])
                prediction = str(model.predict(features)[0]).lower()
                if prediction == "positive":
                    st.markdown('<div class="result positive"><div style="color:#047857;font-size:.75rem;font-weight:700;">PREDICTED SENTIMENT</div><h2>😊 Positive</h2>Customers are expressing a positive opinion.</div>', unsafe_allow_html=True)
                elif prediction == "negative":
                    st.markdown('<div class="result negative"><div style="color:#be123c;font-size:.75rem;font-weight:700;">PREDICTED SENTIMENT</div><h2>😞 Negative</h2>Customers are expressing a negative opinion.</div>', unsafe_allow_html=True)
                else:
                    st.success(f"Predicted sentiment: {prediction.title()}")
                if hasattr(model, "predict_proba"):
                    st.markdown("#### Prediction confidence")
                    for label, score in zip(model.classes_, model.predict_proba(features)[0]):
                        st.write(f"**{str(label).title()}** — {score:.1%}")
                        st.progress(float(score))
                with st.expander("View cleaned text"):
                    st.write(cleaned)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### 📌 Project overview")
    st.markdown("**Task**  \nBinary sentiment classification")
    st.markdown("**Output classes**  \n😊 Positive · 😞 Negative")
    st.divider()
    st.markdown("### ⚙️ Model pipeline")
    st.markdown("Customer review\n\n↓\n\nText preprocessing\n\n↓\n\nCountVectorizer\n\n↓\n\nLogistic Regression\n\n↓\n\nSentiment prediction")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<p style="text-align:center;color:#64748b;margin-top:28px;">Sentiment Studio · Customer Feedback Analyzer</p>', unsafe_allow_html=True)



# import re
# from pathlib import Path
# import joblib
# import streamlit as st

# # ---------------------------------
# # PAGE CONFIGURATION
# # ---------------------------------

# st.set_page_config(
#     page_title="Sentiment Studio",
#     page_icon="💬",
#     layout="wide"
# )

# BASE = Path(__file__).resolve().parent

# MODEL_PATH = BASE / "sentiment_model.pkl"
# VECTORIZER_PATH = BASE / "sentiment_vectorizer.pkl"


# # ---------------------------------
# # TEXT PREPROCESSING
# # ---------------------------------

# def preprocess(text):
#     text = text.lower()
#     text = re.sub(r'[^a-z\s]', ' ', text)
#     text = re.sub(r'\s+', ' ', text).strip()
#     return text


# # ---------------------------------
# # LOAD TRAINED MODEL
# # ---------------------------------

# @st.cache_resource
# def load_artifacts():
#     model = joblib.load(MODEL_PATH)
#     vectorizer = joblib.load(VECTORIZER_PATH)
#     return model, vectorizer


# # ---------------------------------
# # CUSTOM CSS
# # ---------------------------------

# st.markdown("""
# <style>

# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

# html, body, [class*="css"] {
#     font-family: 'DM Sans', sans-serif;
# }

# .stApp {
#     background: #f1f3fa;
#     color: #172033;
# }

# /* Main content */

# .block-container {
#     padding-top: 2rem;
#     padding-bottom: 3rem;
# }

# /* Sidebar */

# [data-testid="stSidebar"] {
#     background: linear-gradient(180deg, #17133b, #25205b);
# }

# [data-testid="stSidebar"] * {
#     color: #ffffff !important;
# }

# [data-testid="stSidebar"] hr {
#     border-color: #514b83;
# }

# /* Headings and normal text */

# h1, h2, h3, h4 {
#     color: #172033 !important;
#     font-weight: 800 !important;
# }

# p, label, .stMarkdown {
#     color: #273449;
# }

# /* Hero section */

# .hero {
#     background: linear-gradient(
#         120deg,
#         #19164b,
#         #4338ca,
#         #7c3aed
#     );
#     padding: 35px;
#     border-radius: 24px;
#     color: white;
#     margin-bottom: 28px;
#     box-shadow: 0 12px 30px rgba(67, 56, 202, 0.20);
# }

# .hero h1 {
#     color: white !important;
#     font-size: 2.3rem;
#     margin: 8px 0;
# }

# .hero p {
#     color: #e0e7ff !important;
#     font-size: 1rem;
# }

# .hero-tag {
#     color: #ddd6fe;
#     font-size: 12px;
#     font-weight: 800;
#     letter-spacing: 2px;
# }

# /* Cards */

# [data-testid="stVerticalBlockBorderWrapper"] {
#     background: #ffffff;
#     border: 1px solid #dce2f0;
#     border-radius: 18px;
#     box-shadow: 0 5px 18px rgba(15, 23, 42, 0.05);
# }

# /* Input area */

# .stTextArea textarea {
#     background: #f8faff !important;
#     color: #172033 !important;
#     border: 1px solid #cbd5e1 !important;
#     border-radius: 12px !important;
#     font-size: 15px !important;
# }

# .stTextArea textarea::placeholder {
#     color: #64748b !important;
# }

# /* Buttons */

# .stButton > button {
#     border-radius: 12px;
#     font-weight: 700;
#     min-height: 43px;
#     border: 1px solid #d4d8ed;
#     color: #30266f;
#     background: #f4f3ff;
#     transition: 0.2s;
# }

# .stButton > button:hover {
#     border-color: #7c3aed;
#     background: #ede9fe;
#     color: #4c1d95;
# }

# /* Primary button */

# .stButton > button[kind="primary"] {
#     background: linear-gradient(90deg, #4338ca, #7c3aed);
#     color: white;
#     border: none;
# }

# .stButton > button[kind="primary"]:hover {
#     background: linear-gradient(90deg, #3730a3, #6d28d9);
#     color: white;
# }

# /* Result cards */

# .result-card {
#     padding: 24px;
#     border-radius: 18px;
#     margin-top: 20px;
#     color: #172033;
# }

# .result-card h2 {
#     margin: 8px 0;
#     font-size: 28px;
# }

# .result-card p {
#     font-size: 14px;
#     margin-bottom: 0;
# }

# .positive-card {
#     background: #dcfce7;
#     border: 1px solid #86efac;
# }

# .positive-card h2 {
#     color: #14532d !important;
# }

# .positive-card p {
#     color: #166534 !important;
# }

# .negative-card {
#     background: #ffe4e6;
#     border: 1px solid #fda4af;
# }

# .negative-card h2 {
#     color: #881337 !important;
# }

# .negative-card p {
#     color: #9f1239 !important;
# }

# /* Confidence */

# .confidence-title {
#     color: #172033;
#     font-weight: 800;
#     font-size: 18px;
# }

# .small-muted {
#     color: #64748b;
#     font-size: 13px;
# }

# /* Pipeline */

# .pipeline-step {
#     background: #f1f0ff;
#     color: #30266f;
#     border: 1px solid #ddd6fe;
#     padding: 12px;
#     border-radius: 11px;
#     text-align: center;
#     font-weight: 700;
#     margin: 6px 0;
# }

# .pipeline-arrow {
#     text-align: center;
#     color: #6d28d9;
#     font-size: 20px;
#     font-weight: 800;
# }

# /* Footer */

# .footer {
#     text-align: center;
#     color: #64748b;
#     font-size: 13px;
#     padding: 25px 0 5px;
# }

# </style>
# """, unsafe_allow_html=True)


# # ---------------------------------
# # SIDEBAR
# # ---------------------------------

# with st.sidebar:

#     st.markdown("## 💬 Sentiment Studio")

#     st.caption("AI-Powered Customer Feedback Analyzer")

#     st.divider()

#     st.markdown("### 📌 About Project")

#     st.write(
#         "An NLP application that understands customer "
#         "feedback and classifies reviews into Positive "
#         "or Negative sentiment."
#     )

#     st.divider()

#     st.markdown("### ⚙️ Technologies")

#     st.write("🐍 Python")
#     st.write("🧠 Machine Learning")
#     st.write("📝 NLP")
#     st.write("📊 Scikit-learn")
#     st.write("🌐 Streamlit")

#     st.divider()

#     st.markdown("### 🎯 Model")

#     st.write("Logistic Regression")

#     st.write("CountVectorizer (Unigrams + Bigrams)")

#     st.divider()

#     st.caption("Sentiment Studio | Mini Project")


# # ---------------------------------
# # HERO HEADER
# # ---------------------------------


# st.markdown("""
# <div class="hero-tag">
#     ARTIFICIAL INTELLIGENCE · NLP
# </div>

# <h1>Understand How Customers Feel 💬</h1>

# <p>
#     Transform customer reviews into meaningful
#     sentiment insights using Machine Learning.
# </p>
# """, unsafe_allow_html=True)



# # ---------------------------------
# # CHECK MODEL FILES
# # ---------------------------------

# if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():

#     st.error(
#         "Model files are missing. Please run train_model.py first."
#     )

#     st.stop()


# try:
#     model, vectorizer = load_artifacts()

# except Exception as e:

#     st.error(f"Unable to load model: {e}")

#     st.stop()


# # ---------------------------------
# # MAIN LAYOUT
# # ---------------------------------

# left, right = st.columns([1.25, 0.75], gap="large")


# # ---------------------------------
# # LEFT: REVIEW INPUT
# # ---------------------------------

# with left:

#     with st.container(border=True):

#         st.markdown("### ✍️ Analyse Customer Review")

#         st.markdown(
#             '<p class="small-muted">'
#             'Enter a customer review to discover its sentiment.'
#             '</p>',
#             unsafe_allow_html=True
#         )

#         col1, col2 = st.columns(2)

#         if col1.button("😊 Positive Example", use_container_width=True):

#             st.session_state.review = (
#                 "The product is amazing and delivery was very fast."
#             )

#         if col2.button("😞 Negative Example", use_container_width=True):

#             st.session_state.review = (
#                 "I am disappointed with the poor quality of this product."
#             )

#         review = st.text_area(
#             "Customer Review",
#             key="review",
#             height=160,
#             placeholder="Example: The product quality is excellent..."
#         )

#         analyse = st.button(
#             "✨ Analyse Sentiment",
#             type="primary",
#             use_container_width=True
#         )


#     # ---------------------------------
#     # PREDICTION
#     # ---------------------------------

#     if analyse:

#         if not review.strip():

#             st.warning("Please enter a customer review.")

#         else:

#             cleaned = preprocess(review)

#             if not cleaned:

#                 st.warning("Please enter readable English words.")

#             else:

#                 features = vectorizer.transform([cleaned])

#                 prediction = str(
#                     model.predict(features)[0]
#                 ).lower()

#                 st.markdown("### 📊 Analysis Result")

#                 if prediction == "positive":

#                     st.markdown("""
#                     <div class="result-card positive-card">

#                         <div style="font-weight:800; letter-spacing:1px;">
#                             PREDICTED SENTIMENT
#                         </div>

#                         <h2>😊 POSITIVE</h2>

#                         <p>
#                             This review expresses a positive
#                             customer experience.
#                         </p>

#                     </div>
#                     """, unsafe_allow_html=True)

#                 elif prediction == "negative":

#                     st.markdown("""
#                     <div class="result-card negative-card">

#                         <div style="font-weight:800; letter-spacing:1px;">
#                             PREDICTED SENTIMENT
#                         </div>

#                         <h2>😞 NEGATIVE</h2>

#                         <p>
#                             This review expresses a negative
#                             customer experience.
#                         </p>

#                     </div>
#                     """, unsafe_allow_html=True)

#                 else:

#                     st.info(f"Predicted sentiment: {prediction.title()}")


#                 # ---------------------------------
#                 # CONFIDENCE SCORE
#                 # ---------------------------------

#                 if hasattr(model, "predict_proba"):

#                     st.markdown("")

#                     st.markdown(
#                         '<div class="confidence-title">'
#                         '🎯 Prediction Confidence'
#                         '</div>',
#                         unsafe_allow_html=True
#                     )

#                     probabilities = model.predict_proba(features)[0]

#                     confidence = float(max(probabilities))

#                     st.metric(
#                         label="Model confidence score",
#                         value=f"{confidence * 100:.2f}%"
#                     )

#                     for label, score in zip(
#                         model.classes_,
#                         probabilities
#                     ):

#                         st.write(
#                             f"**{str(label).title()}** — {score:.2%}"
#                         )

#                         st.progress(float(score))


#                 with st.expander("🔍 View Preprocessed Text"):

#                     st.write(cleaned)


# # ---------------------------------
# # RIGHT: PROJECT OVERVIEW
# # ---------------------------------

# with right:

#     with st.container(border=True):

#         st.markdown("### 📌 Project Overview")

#         st.markdown("**Project Name**")

#         st.write("Customer Sentiment Analysis")

#         st.divider()

#         st.markdown("**Classification Type**")

#         st.write("Binary Sentiment Classification")

#         st.divider()

#         st.markdown("**Output Categories**")

#         st.markdown("🟢 Positive")

#         st.markdown("🔴 Negative")

#         st.divider()

#         st.markdown("### ⚙️ Model Pipeline")

#         st.markdown("""
#         <div class="pipeline-step">
#             📝 Customer Review
#         </div>

#         <div class="pipeline-arrow">↓</div>

#         <div class="pipeline-step">
#             🧹 Text Preprocessing
#         </div>

#         <div class="pipeline-arrow">↓</div>

#         <div class="pipeline-step">
#             🔢 CountVectorizer
#         </div>

#         <div class="pipeline-arrow">↓</div>

#         <div class="pipeline-step">
#             🧠 Logistic Regression
#         </div>

#         <div class="pipeline-arrow">↓</div>

#         <div class="pipeline-step">
#             📊 Sentiment Prediction
#         </div>
#         """, unsafe_allow_html=True)


# # ---------------------------------
# # FOOTER
# # ---------------------------------

# st.markdown("""
# <div class="footer">
#     💜 Sentiment Studio · AI Customer Feedback Analyzer
#     <br>
#     Built with Python, NLP, Machine Learning and Streamlit
# </div>
# """, unsafe_allow_html=True)