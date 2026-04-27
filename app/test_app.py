# =============================================================
# app.py - IMPROVED VERSION
# Adaptive Detection of Evolving Language-Based Cyber Attacks
# Day 6 - Enhanced Streamlit Web Interface
# =============================================================

import os
import sys
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import hstack, csr_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH

# =============================================================
# PAGE CONFIG
# =============================================================

st.set_page_config(
    page_title = "Cyber Attack Detector",
    page_icon  = "🛡️",
    layout     = "wide"
)

# =============================================================
# CATEGORY INFO
# =============================================================

CATEGORY_INFO = {
    0: {
        'name'   : 'Safe Message',
        'emoji'  : '✅',
        'color'  : 'green',
        'desc'   : 'This message appears to be safe and legitimate.',
        'advice' : 'No action needed. This message is not malicious.'
    },
    1: {
        'name'   : 'Phishing Attack',
        'emoji'  : '🎣',
        'color'  : 'red',
        'desc'   : 'This message attempts to steal your credentials or personal information.',
        'advice' : 'Do NOT click any links or provide any personal information.'
    },
    2: {
        'name'   : 'Urgency Manipulation',
        'emoji'  : '⚡',
        'color'  : 'orange',
        'desc'   : 'This message creates artificial urgency to force quick action.',
        'advice' : 'Take your time. Legitimate services never demand immediate action.'
    },
    3: {
        'name'   : 'Authority Impersonation',
        'emoji'  : '🎭',
        'color'  : 'red',
        'desc'   : 'This message pretends to be from a trusted authority.',
        'advice' : 'Verify directly with the organization. Never respond to this message.'
    },
    4: {
        'name'   : 'Financial Scam',
        'emoji'  : '💰',
        'color'  : 'red',
        'desc'   : 'This message offers fake financial rewards to trick you.',
        'advice' : 'This is a scam. Never send money or share bank details.'
    },
    5: {
        'name'   : 'Malware / Suspicious Link',
        'emoji'  : '🦠',
        'color'  : 'red',
        'desc'   : 'This message contains suspicious links that may install malware.',
        'advice' : 'Do NOT click any links or download any attachments.'
    },
    6: {
        'name'   : 'Subtle Urgency',
        'emoji'  : '⏳',
        'color'  : 'orange',
        'desc'   : 'This message uses subtle language to create a sense of urgency.',
        'advice' : 'Take your time. Legitimate services never demand immediate action.'
    }
}

# =============================================================
# IMPROVED KEYWORD DICTIONARIES
# =============================================================

URGENCY_WORDS = [
    'urgent', 'immediately', 'now', 'hurry', 'fast',
    'quickly', 'limited', 'expire', 'deadline', 'asap',
    'right away', 'instant', 'critical', 'emergency',
    'last chance', 'act now', 'dont wait', 'time sensitive',
    'expiring', 'final notice', 'immediate action', 'within 24 hours',
    'within 30 minutes', 'today only', 'before it expires'
]

FEAR_WORDS = [
    'blocked', 'suspended', 'terminated', 'closed',
    'illegal', 'lawsuit', 'arrested', 'virus', 'hacked',
    'compromised', 'stolen', 'fraud', 'unauthorized',
    'suspicious', 'alert', 'warning', 'danger',
    'locked', 'deactivated', 'banned', 'restricted',
    'breach', 'attack', 'threat', 'malicious', 'infected',
    'security issue', 'unusual activity', 'unauthorized access'
]

AUTHORITY_WORDS = [
    'bank', 'rbi', 'sbi', 'hdfc', 'icici', 'axis',
    'government', 'police', 'irs', 'fbi', 'cia', 'cbi',
    'ceo', 'manager', 'admin', 'administrator', 'official',
    'support', 'helpdesk', 'microsoft', 'apple', 'paypal',
    'amazon', 'netflix', 'google', 'facebook', 'instagram',
    'it department', 'security team', 'customer service',
    'income tax', 'tax department', 'legal department',
    'human resources', 'hr department', 'your boss',
    'account', 'verified', 'authorized', 'official notice'
]

GREED_WORDS = [
    'free', 'win', 'winner', 'prize', 'reward', 'bonus',
    'lottery', 'million', 'cash', 'money', 'earn',
    'investment', 'profit', 'guaranteed', 'offer',
    'discount', 'congratulation', 'selected', 'chosen',
    'exclusive', 'special offer', 'limited offer',
    'double your', 'triple your', 'get rich',
    'passive income', 'work from home', 'easy money',
    'claim now', 'you have won', 'lucky winner'
]

CREDENTIAL_WORDS = [
    'password', 'username', 'login', 'credential',
    'verify', 'verification', 'confirm', 'otp',
    'pin', 'ssn', 'credit card', 'account number',
    'bank detail', 'card number', 'cvv', 'expiry',
    'date of birth', 'social security', 'personal detail',
    'identity', 'id proof', 'kyc', 'authentication'
]

LINK_WORDS = [
    'click', 'link', 'http', 'www', 'download',
    'attachment', 'open', 'visit', 'follow', 'tap',
    'access', 'log in', 'sign in', 'update',
    'install', 'exe', 'zip', 'pdf attachment',
    'here to verify', 'click below', 'button below',
    'scan qr', 'open attachment', 'download now'
]

SUBTLE_URGENCY_WORDS = [
    "no rush", "at your convenience", "quickly", "as soon as possible",
    "when you can", "to proceed", "to continue", "to complete"
]

KEYWORD_GROUPS = {
    'Urgency'    : URGENCY_WORDS,
    'Fear'       : FEAR_WORDS,
    'Authority'  : AUTHORITY_WORDS,
    'Greed'      : GREED_WORDS,
    'Credential' : CREDENTIAL_WORDS,
    'Malware Link': LINK_WORDS,
    'Subtle Urgency': SUBTLE_URGENCY_WORDS
}

# Scaling factor — makes psychological features
# compete with 10,000 TF-IDF features
PSYCH_SCALE = 20

# Priority override thresholds
AUTHORITY_THRESHOLD = 2
LINK_THRESHOLD      = 2
URGENCY_THRESHOLD   = 3
SUBTLE_URGENCY_THRESHOLD = 2

# =============================================================
# LOAD MODEL
# =============================================================

@st.cache_resource
def load_model():
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

# =============================================================
# TEXT CLEANING
# =============================================================

def clean_text(text):
    from nltk.corpus import stopwords
    from nltk.stem   import WordNetLemmatizer

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in stop_words and len(w) > 2
    ]
    return ' '.join(tokens)

# =============================================================
# EXTRACT PSYCHOLOGICAL FEATURES (SCALED)
# =============================================================

def extract_psych(text):
    t = text.lower()
    raw = np.array([[
        sum(1 for w in URGENCY_WORDS    if w in t),
        sum(1 for w in FEAR_WORDS       if w in t),
        sum(1 for w in AUTHORITY_WORDS  if w in t),
        sum(1 for w in GREED_WORDS      if w in t),
        sum(1 for w in CREDENTIAL_WORDS if w in t),
        sum(1 for w in LINK_WORDS       if w in t),
        sum(1 for w in SUBTLE_URGENCY_WORDS if w in t),
    ]])
    # Scale up so psych features compete with TF-IDF
    return raw * PSYCH_SCALE

# =============================================================
# PRIORITY LOGIC — SMART OVERRIDE
# =============================================================

def apply_priority_logic(pred_class, all_proba, text):
    """
    Apply rule-based override on top of ML prediction.
    Catches cases where ML misclassifies due to feature overlap.
    """
    t = text.lower()

    authority_score = sum(1 for w in AUTHORITY_WORDS if w in t)
    link_score      = sum(1 for w in LINK_WORDS      if w in t)
    urgency_score   = sum(1 for w in URGENCY_WORDS   if w in t)
    credential_score= sum(1 for w in CREDENTIAL_WORDS if w in t)
    greed_score     = sum(1 for w in GREED_WORDS     if w in t)
    subtle_urgency_score = sum(1 for w in SUBTLE_URGENCY_WORDS if w in t)

    # Rule 1: Authority + Link = Authority Impersonation
    if (authority_score >= AUTHORITY_THRESHOLD and
            link_score >= LINK_THRESHOLD):
        return 3  # authority_impersonation

    # Rule 2: Credential + Urgency = Phishing
    if (credential_score >= 2 and urgency_score >= 2):
        return 1  # phishing

    # Rule 3: High greed = Financial Scam
    if greed_score >= 4:
        return 4  # financial_scam

    # Rule 4: Subtle urgency = Subtle Urgency
    if subtle_urgency_score >= 2:
        return 6  # subtle_urgency

    # No override — keep ML prediction
    return pred_class

# =============================================================
# GET TOP 2 PREDICTIONS
# =============================================================

def get_top2_predictions(all_proba):
    top2_indices = all_proba.argsort()[-2:][::-1]
    return [
        {
            'class'     : idx,
            'name'      : CATEGORY_INFO[idx]['name'],
            'emoji'     : CATEGORY_INFO[idx]['emoji'],
            'probability': all_proba[idx] * 100
        }
        for idx in top2_indices
    ]

# =============================================================
# FIND TRIGGERED KEYWORDS
# =============================================================

def find_triggered_keywords(text):
    t        = text.lower()
    triggered = {}
    for group_name, words in KEYWORD_GROUPS.items():
        found = [w for w in words if w in t]
        if found:
            triggered[group_name] = found
    return triggered

# =============================================================
# PREDICT (FULL PIPELINE)
# =============================================================

def predict(text, model, vectorizer):
    # Clean text
    cleaned = clean_text(text)

    # Build features
    tfidf    = vectorizer.transform([cleaned])
    psych    = extract_psych(text)  # already scaled
    combined = hstack([tfidf, csr_matrix(psych)])

    # ML prediction
    pred_class = model.predict(combined)[0]
    all_proba  = model.predict_proba(combined)[0]
    confidence = all_proba[pred_class] * 100

    # Apply priority override
    final_class = apply_priority_logic(pred_class, all_proba, text)

    # Get top 2 predictions
    top2 = get_top2_predictions(all_proba)

    return final_class, confidence, all_proba, top2, cleaned

# =============================================================
# MAIN APP UI
# =============================================================

def main():
    # ── Header ──
    st.markdown("""
        <h1 style='text-align:center; color:#1f3c6e;'>
            🛡️ Cyber Attack Detector
        </h1>
        <p style='text-align:center; color:#555; font-size:16px;'>
            Adaptive Detection of Evolving Language-Based Cyber Attacks
            Using NLP and Machine Learning
        </p>
        <hr>
    """, unsafe_allow_html=True)

    # ── Load model ──
    try:
        model, vectorizer = load_model()
    except Exception as e:
        st.error(f"Model not found! Please run train_model.py first.\nError: {e}")
        return

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### 📊 System Info")
        st.info("""
        **Model:** Random Forest
        **Accuracy:** 98.18%
        **Categories:** 6 attack types
        **Features:** TF-IDF + Psychological (scaled ×20)
        **Priority Logic:** Enabled
        """)

        st.markdown("### 🎯 Attack Categories")
        for cat_id, info in CATEGORY_INFO.items():
            st.markdown(f"{info['emoji']} **{info['name']}**")

        st.markdown("### 📝 Try Examples")
        examples = {
            "Phishing"            : "Your bank account has been compromised. Verify your credentials and OTP immediately to avoid suspension.",
            "Urgency Attack"      : "URGENT: Your account expires in 30 minutes. Act now or lose access forever!",
            "Financial Scam"      : "Congratulations! You have won a lottery prize of $1,000,000. Claim your free reward now.",
            "Authority Attack"    : "This is Microsoft IT support. Your computer has a virus. Send your password immediately.",
            "Malware Link"        : "Click this link to download your free gift: http://suspicious-site.com/attachment",
            "Safe Message"        : "Hey, are we still meeting for lunch tomorrow at 1pm?",
            "Subtle Urgency"      : "To proceed with your request, please update your account information at your earliest convenience."
        }

        selected = st.selectbox(
            "Select example:",
            ["-- Select --"] + list(examples.keys())
        )

    # ── Main layout ──
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### 📨 Enter Message to Analyze")
        default_text = examples[selected] if selected != "-- Select --" else ""
        user_input   = st.text_area(
            "Paste any email, SMS, or chat message:",
            value       = default_text,
            height      = 180,
            placeholder = "Type or paste a message here..."
        )
        analyze_btn = st.button(
            "🔍 Analyze Message",
            type                = "primary",
            use_container_width = True
        )

    with col2:
        st.markdown("### 💡 How it works")
        st.markdown("""
        1. Paste any message
        2. Click **Analyze**
        3. AI detects attack type
        4. See confidence score
        5. View triggered keywords
        """)
        st.markdown("### ⚠️ Never Share")
        st.warning("""
        - Passwords or PINs
        - OTP codes
        - Bank details
        - Personal info
        """)

    # ── Analysis result ──
    if analyze_btn and user_input.strip():
        with st.spinner("Analyzing message..."):
            final_class, confidence, all_proba, top2, cleaned = predict(
                user_input, model, vectorizer
            )

        info = CATEGORY_INFO[final_class]

        st.markdown("---")
        st.markdown("## 🔎 Analysis Result")

        # ── Main result ──
        if final_class == 0:
            st.success(f"""
            ### {info['emoji']} {info['name']}
            {info['desc']}
            ✅ {info['advice']}
            """)
        else:
            st.error(f"""
            ### {info['emoji']} {info['name']} Detected!
            {info['desc']}
            🚨 {info['advice']}
            """)

        # ── Metrics row ──
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Detection", info['name'])
        with col_b:
            st.metric("Confidence", f"{all_proba[final_class]*100:.1f}%")
        with col_c:
            st.metric("Risk Level",
                      "LOW" if final_class == 0 else "HIGH")
        with col_d:
            st.metric("Priority Logic",
                      "Active" if final_class != top2[0]['class'] else "Not triggered")

        st.progress(all_proba[final_class])

        # ── Top 2 predictions ──
        st.markdown("### 🥇 Top 2 Predictions")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.info(f"""
            **Primary:** {top2[0]['emoji']} {top2[0]['name']}
            Probability: **{top2[0]['probability']:.1f}%**
            """)
        with col_p2:
            st.info(f"""
            **Secondary:** {top2[1]['emoji']} {top2[1]['name']}
            Probability: **{top2[1]['probability']:.1f}%**
            """)

        # ── All probabilities ──
        st.markdown("### 📈 All Category Probabilities")
        prob_data = sorted(
            [(CATEGORY_INFO[i]['name'], all_proba[i])
             for i in range(6)],
            key=lambda x: x[1], reverse=True
        )
        for name, prob in prob_data:
            st.progress(float(prob),
                        text=f"{name}: {prob*100:.2f}%")

        # ── Triggered keywords ──
        triggered = find_triggered_keywords(user_input)
        if triggered:
            st.markdown("### 🚩 Triggered Warning Keywords")
            cols = st.columns(min(len(triggered), 3))
            for idx, (group, words) in enumerate(triggered.items()):
                with cols[idx % 3]:
                    st.markdown(f"**{group}**")
                    for w in words[:5]:
                        st.markdown(
                            f"<span style='background:#ffe0e0;"
                            f"padding:2px 8px;border-radius:4px;"
                            f"color:#c00;font-size:13px'>{w}</span> ",
                            unsafe_allow_html=True
                        )

        # ── Psychological scores ──
        st.markdown("### 🧠 Psychological Feature Scores")
        t = user_input.lower()
        psych_scores = {
            'Urgency'    : sum(1 for w in URGENCY_WORDS    if w in t),
            'Fear'       : sum(1 for w in FEAR_WORDS       if w in t),
            'Authority'  : sum(1 for w in AUTHORITY_WORDS  if w in t),
            'Greed'      : sum(1 for w in GREED_WORDS      if w in t),
            'Credential' : sum(1 for w in CREDENTIAL_WORDS if w in t),
            'Malware Link': sum(1 for w in LINK_WORDS      if w in t),
            'Subtle Urgency': sum(1 for w in SUBTLE_URGENCY_WORDS if w in t)
        }
        max_score = max(psych_scores.values()) if max(psych_scores.values()) > 0 else 1
        for feature, score in psych_scores.items():
            st.progress(
                score / max_score if max_score > 0 else 0,
                text=f"{feature}: {score} keyword(s) matched"
            )

        # ── NLP cleaned text ──
        with st.expander("🔬 View cleaned text (after NLP processing)"):
            st.code(cleaned)

        # ── Priority logic explanation ──
        with st.expander("⚙️ Priority Logic Details"):
            t       = user_input.lower()
            auth_sc = sum(1 for w in AUTHORITY_WORDS  if w in t)
            link_sc = sum(1 for w in LINK_WORDS       if w in t)
            urg_sc  = sum(1 for w in URGENCY_WORDS    if w in t)
            cred_sc = sum(1 for w in CREDENTIAL_WORDS if w in t)
            greed_sc= sum(1 for w in GREED_WORDS      if w in t)
            subtle_urgency_sc = sum(1 for w in SUBTLE_URGENCY_WORDS if w in t)


            st.markdown(f"""
            | Rule | Score | Threshold | Triggered |
            |---|---|---|---|
            | Authority score | {auth_sc} | ≥ {AUTHORITY_THRESHOLD} | {'✅' if auth_sc >= AUTHORITY_THRESHOLD else '❌'} |
            | Link score | {link_sc} | ≥ {LINK_THRESHOLD} | {'✅' if link_sc >= LINK_THRESHOLD else '❌'} |
            | Urgency score | {urg_sc} | ≥ {URGENCY_THRESHOLD} | {'✅' if urg_sc >= URGENCY_THRESHOLD else '❌'} |
            | Credential score | {cred_sc} | ≥ 2 | {'✅' if cred_sc >= 2 else '❌'} |
            | Greed score | {greed_sc} | ≥ 4 | {'✅' if greed_sc >= 4 else '❌'} |
            | Subtle Urgency score | {subtle_urgency_sc} | ≥ 2 | {'✅' if subtle_urgency_sc >= 2 else '❌'} | 
            """)

    elif analyze_btn and not user_input.strip():
        st.warning("Please enter a message to analyze!")

    # ── Footer ──
    st.markdown("---")
    st.markdown("""
        <p style='text-align:center; color:#aaa; font-size:13px;'>
        Adaptive Detection of Evolving Language-Based Cyber Attacks
        Using NLP and Machine Learning | College Project
        </p>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()