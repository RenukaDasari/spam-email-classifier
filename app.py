# ============================================================
# app.py — Streamlit Web App for Spam Classifier
# Run with: streamlit run app.py
# ============================================================

import os
import pickle
import streamlit as st

script_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(script_dir, "models")

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main { padding-top: 2rem; }
    .spam-box {
        background: #fff0f0;
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .ham-box {
        background: #f0fff4;
        border: 2px solid #21c55d;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .spam-title { color: #cc0000; font-size: 1.8rem; font-weight: 700; }
    .ham-title  { color: #166534; font-size: 1.8rem; font-weight: 700; }
    .conf-text  { font-size: 1rem; color: #555; margin-top: 0.5rem; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path   = os.path.join(models_dir, 'spam_model.pkl')
    vec_path     = os.path.join(models_dir, 'vectorizer.pkl')
    metrics_path = os.path.join(models_dir, 'metrics.pkl')

    if not os.path.exists(model_path):
        return None, None, None

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    with open(metrics_path, 'rb') as f:
        metrics = pickle.load(f)

    return model, vectorizer, metrics

model, vectorizer, metrics = load_model()

# ── Header ───────────────────────────────────────────────────
st.title("📧 Spam Email Classifier")
st.markdown("**Task 1 — AI Internship | Kodbud**")
st.markdown("Detects whether a message is **spam** or **safe (ham)** using TF-IDF + Naive Bayes.")
st.divider()

# ── Model not trained warning ─────────────────────────────────
if model is None:
    st.error("⚠️ Model not found! Please run `python train.py` first.")
    st.code("python train.py", language="bash")
    st.stop()

# ── Model metrics row ─────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("✅ Accuracy", f"{metrics['accuracy']*100:.2f}%")
with col2:
    st.metric("📊 Algorithm", "Naive Bayes")
with col3:
    st.metric("📝 Dataset", "5,572 SMS")

st.divider()

# ── Input area ───────────────────────────────────────────────
st.subheader("🔍 Check a Message")

message = st.text_area(
    "Enter an email or SMS message:",
    height=150,
    placeholder="Type or paste your message here..."
)

# ── Sample messages ──────────────────────────────────────────
st.markdown("**💡 Try a sample:**")

samples = {
    "🔴 Free iPhone spam"  : "Congratulations! You've won a FREE iPhone. Click here to claim your prize now: bit.ly/win999",
    "🔴 Bank phishing"     : "URGENT: Your bank account has been suspended. Verify your details immediately at secure-login.xyz",
    "🔴 Lottery scam"      : "You have won £1,000,000 in the UK lottery! Reply with your name and address to claim.",
    "🟢 Normal message"    : "Hey, are we still on for lunch today? Let me know what time works for you.",
    "🟢 Homework message"  : "Can you send me the homework notes from today's class please?",
    "🟢 Meeting reminder"  : "The project meeting has been rescheduled to 3pm tomorrow. Please confirm attendance.",
}

cols = st.columns(3)
for i, (label, text) in enumerate(samples.items()):
    with cols[i % 3]:
        if st.button(label, use_container_width=True):
            st.session_state['sample_text'] = text
            st.rerun()

if 'sample_text' in st.session_state:
    message = st.session_state['sample_text']
    st.session_state.pop('sample_text')

# ── Classify button ──────────────────────────────────────────
st.markdown("")
classify_btn = st.button("🚀 Classify Message", type="primary", use_container_width=True)

if classify_btn:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        vec        = vectorizer.transform([message])
        pred       = model.predict(vec)[0]
        prob       = model.predict_proba(vec)[0]
        confidence = max(prob) * 100
        spam_prob  = prob[1] * 100
        ham_prob   = prob[0] * 100

        if pred == 1:
            st.markdown(f"""
            <div class="spam-box">
                <div class="spam-title">🚨 SPAM</div>
                <div class="conf-text">This message is likely spam.</div>
                <div class="conf-text"><strong>Confidence: {confidence:.1f}%</strong></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="ham-box">
                <div class="ham-title">✅ SAFE (Ham)</div>
                <div class="conf-text">This message looks legitimate.</div>
                <div class="conf-text"><strong>Confidence: {confidence:.1f}%</strong></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("**📊 Probability Breakdown**")
        st.progress(int(ham_prob),  text=f"Ham (Safe): {ham_prob:.1f}%")
        st.progress(int(spam_prob), text=f"Spam: {spam_prob:.1f}%")

# ── How it works section ──────────────────────────────────────
st.divider()
with st.expander("⚙️ How does it work?"):
    st.markdown("""
    1. **Dataset** — 5,572 labeled SMS messages (ham/spam) from UCI ML Repository
    2. **TF-IDF Vectorizer** — Converts text into numerical features based on word frequency
    3. **Naive Bayes** — Calculates probability of spam vs ham based on word patterns
    4. **Prediction** — Returns label + confidence score for any new message

    **Pipeline:**
    ```
    Raw Text → TF-IDF Vectorizer → Naive Bayes → Spam / Ham
    ```
    """)

with st.expander("📁 Project Files"):
    st.markdown("""
    | File | Purpose |
    |------|---------|
    | `train.py` | Download dataset & train model |
    | `app.py` | This Streamlit web app |
    | `models/spam_model.pkl` | Saved trained model |
    | `models/vectorizer.pkl` | Saved TF-IDF vectorizer |
    """)

st.divider()
st.caption("Built with Scikit-learn + Streamlit · Task 1 · AI Internship · Kodbud")
