# =============================================================
# app.py — Two-Layer Detection System
# Layer 1: ML Model | Layer 2: Rule Engine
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
from config import MODEL_PATH, VECTORIZER_PATH
from src.rules_engine import run_rule_engine, RuleEngineResult

st.set_page_config(
    page_title="Cyber Attack Detector",
    page_icon="🛡️",
    layout="wide"
)

# =============================================================
# CATEGORY INFO
# =============================================================

CATEGORY_INFO = {
    'safe': {
        'id': 0, 'emoji': '✅', 'color': 'green',
        'desc': 'This message appears safe and legitimate.',
        'advice': 'No action needed.'
    },
    'phishing': {
        'id': 1, 'emoji': '🎣', 'color': 'red',
        'desc': 'Attempts to steal credentials or personal information.',
        'advice': 'Do NOT click links or provide any personal information.'
    },
    'urgency_manipulation': {
        'id': 2, 'emoji': '⚡', 'color': 'orange',
        'desc': 'Creates artificial urgency to force quick action.',
        'advice': 'Take your time. Legitimate services never demand immediate action.'
    },
    'authority_impersonation': {
        'id': 3, 'emoji': '🎭', 'color': 'red',
        'desc': 'Pretends to be from a trusted authority.',
        'advice': 'Verify directly with the organization. Do not respond.'
    },
    'financial_scam': {
        'id': 4, 'emoji': '💰', 'color': 'red',
        'desc': 'Offers fake financial rewards to trick you.',
        'advice': 'Never send money or share bank details.'
    },
    'malware_suspicious_link': {
        'id': 5, 'emoji': '🦠', 'color': 'red',
        'desc': 'Contains suspicious links or malware delivery attempts.',
        'advice': 'Do NOT click links or download attachments.'
    },
    'credential_theft': {
        'id': 6, 'emoji': '🔑', 'color': 'red',
        'desc': 'Specifically targets your passwords, OTPs, or account access.',
        'advice': 'Never share OTPs, passwords, or PINs with anyone.'
    }
}

RISK_COLORS = {
    'LOW'     : '🟢',
    'MEDIUM'  : '🟡',
    'HIGH'    : '🟠',
    'CRITICAL': '🔴'
}

# =============================================================
# KEYWORD LISTS — for feature extraction
# =============================================================

URGENCY_WORDS    = ['urgent','immediately','now','hurry','fast','quickly',
                    'limited','expire','deadline','asap','instant','critical','emergency']
FEAR_WORDS       = ['blocked','suspended','terminated','closed','illegal',
                    'lawsuit','arrested','virus','hacked','compromised',
                    'stolen','fraud','unauthorized','suspicious','alert','warning','danger']
AUTHORITY_WORDS  = ['bank','rbi','sbi','hdfc','government','police','irs','fbi',
                    'ceo','manager','admin','administrator','official','support',
                    'helpdesk','microsoft','apple','paypal','amazon','netflix',
                    'google','security team','it department']
GREED_WORDS      = ['free','win','winner','prize','reward','bonus','lottery',
                    'million','cash','money','earn','investment','profit',
                    'guaranteed','offer','discount','congratulation','selected']
CREDENTIAL_WORDS = ['password','username','login','credential','verify',
                    'verification','confirm','otp','pin','ssn','credit card',
                    'account number','cvv','expiry']
LINK_WORDS       = ['click','link','http','www','download','attachment',
                    'open','visit','follow','tap','access','sign in','update','install']
PHISHING_PHRASES = [
    "upload your credentials","confirm your login details",
    "verify your account","enter your password",
    "provide your otp","update your account information"
]
SUBTLE_ATTACK_PHRASES = [
    "as discussed","to proceed","to continue",
    "no rush but","when you can","for completion","as per request"
]

OBFUSCATION_PATTERNS = [
    r'[0-9@$!]{2,}[a-z]{1,3}[0-9@$!]{2,}',
    r'\b[a-z]*[0-9]+[a-z]+[0-9]+[a-z]*\b',
    r'(?:[a-f0-9]{2}){4,}',
    r'[A-Za-z0-9+/]{20,}={0,2}',
    r'\u200b|\u200c|\u200d|\ufeff',
    r'(.)\1{4,}',
    r'\b(?:v3rify|s3cur|acc0unt|cl1ck|fr33)\b',
]
MIXED_SIGNAL_PATTERNS = [
    r'\b(trusted|verified|official|secure|legitimate)\b',
    r'\b(urgent|immediately|act now|expire|suspend)\b',
    r'\b(limited time|last chance|final notice)\b',
    r'\b(confirm|validate|update).{0,30}(account|info)\b',
    r'\b(no risk|100%|guaranteed).{0,30}(click|link|open)\b',
    r'\b(bank|paypal|amazon|apple).{0,20}(verify|login|secure)\b',
]
SUBTLE_MANIPULATION_PATTERNS = [
    r'\b(you have been selected|specially chosen|exclusive offer)\b',
    r'\b(as a valued|dear customer|dear friend|dear member)\b',
    r'\b(just for you|you deserve|reward|congratulations)\b',
    r'\b(only a few left|running out|almost gone|limited spots)\b',
    r'\b(as per our records|our system (detected|noticed)|we noticed)\b',
    r'\b(on behalf of|authorized by|in partnership with)\b',
    r'\b(no strings attached|completely free|risk.?free)\b',
]
CONTEXT_ATTACK_PATTERNS = [
    r'\b(wire transfer|bank (transfer|account)|routing number|swift code)\b',
    r'\b(irs|tax refund|tax return|stimulus|government (grant|payment))\b',
    r'\b(legal action|lawsuit|court order|warrant|law enforcement)\b',
    r'\b(covid|pandemic|vaccine|health (alert|warning|crisis))\b',
    r'\b(job offer|hiring|employment|hr department|onboarding|payroll)\b',
    r'\b(natural disaster|flood|earthquake|relief (fund|payment)|donation)\b',
]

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
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# =============================================================
# FEATURE EXTRACTION
# =============================================================

def _count_matches(text, patterns):
    if not isinstance(text, str): return 0
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))

def _score_to_class(count):
    if count == 0: return 0
    elif count <= 2: return 1
    elif count <= 4: return 2
    else: return 3

def extract_psych(text):
    t = text.lower()
    phrase_score = sum(2 for p in PHISHING_PHRASES      if p in t)
    subtle_score = sum(1 for p in SUBTLE_ATTACK_PHRASES if p in t)
    credential   = sum(1 for w in CREDENTIAL_WORDS if w in t) * 5
    authority    = sum(1 for w in AUTHORITY_WORDS  if w in t)
    link         = sum(1 for w in LINK_WORDS       if w in t)
    fear         = sum(1 for w in FEAR_WORDS       if w in t)
    urgency      = sum(1 for w in URGENCY_WORDS    if w in t)
    greed        = sum(1 for w in GREED_WORDS      if w in t)
    return np.array([[
        credential, authority, link,
        phrase_score * 4, subtle_score * 2,
        fear, urgency, greed
    ]])

def extract_attack_patterns(text):
    return np.array([[
        _score_to_class(_count_matches(text, OBFUSCATION_PATTERNS)),
        _score_to_class(_count_matches(text, MIXED_SIGNAL_PATTERNS)),
        _score_to_class(_count_matches(text, SUBTLE_MANIPULATION_PATTERNS)),
        _score_to_class(_count_matches(text, CONTEXT_ATTACK_PATTERNS)),
    ]])

# =============================================================
# FULL PREDICTION PIPELINE
# =============================================================

def predict(text, model, vectorizer):
    cleaned  = clean_text(text)
    tfidf    = vectorizer.transform([cleaned])
    psych    = extract_psych(text)
    attack   = extract_attack_patterns(text)
    combined = hstack([tfidf, csr_matrix(psych * 10), csr_matrix(attack)])

    ml_pred    = int(model.predict(combined)[0])
    ml_proba   = model.predict_proba(combined)[0]
    ml_conf    = float(ml_proba[ml_pred])

    # Run rule engine
    rule_result = run_rule_engine(text, ml_pred, ml_conf)

    # Get final category name
    CATEGORY_NAMES = list(CATEGORY_INFO.keys())
    final_cat = rule_result.final_category
    if final_cat not in CATEGORY_INFO:
        final_cat = 'phishing'

    return {
        'final_category'  : final_cat,
        'ml_category'     : CATEGORY_NAMES[ml_pred] if ml_pred < len(CATEGORY_NAMES) else 'phishing',
        'ml_confidence'   : ml_conf,
        'ml_proba'        : ml_proba,
        'rule_result'     : rule_result,
        'cleaned_text'    : cleaned,
        'rule_override'   : rule_result.rule_override
    }

# =============================================================
# MAIN UI
# =============================================================

def main():
    st.markdown("""
        <h1 style='text-align:center;color:#1f3c6e;'>
            🛡️ Cyber Attack Detector
        </h1>
        <p style='text-align:center;color:#555;font-size:16px;'>
            Two-layer detection: ML Model + Rule Engine
        </p><hr>
    """, unsafe_allow_html=True)

    try:
        model, vectorizer = load_model()
    except Exception as e:
        st.error(f"Model not found! Run train_model.py first.\n{e}")
        return

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### 📊 System Info")
        st.info("""
        **Layer 1:** Random Forest ML
        **Layer 2:** 8-Rule Engine
        **Accuracy:** 98.18%
        **Categories:** 7 attack types
        **Features:** TF-IDF + 12 engineered
        """)

        st.markdown("### 🎯 Categories")
        for cat, info in CATEGORY_INFO.items():
            st.markdown(f"{info['emoji']} {cat.replace('_',' ').title()}")

        st.markdown("### 📝 Examples")
        examples = {
            "Subtle authority attack" : "As a valued customer of HDFC Bank, we noticed unusual activity. Please verify your account details to avoid suspension.",
            "Context — legal hook"   : "This is a notice from the Income Tax Department. A warrant has been issued for your arrest due to tax evasion. Call immediately.",
            "Obfuscation attack"     : "V3r1fy your acc0unt n0w or it w1ll be cl0sed: http://secure-bank.tk/l0gin",
            "Credential theft"       : "Your OTP is required to complete verification. Please share your OTP and password immediately to avoid account closure.",
            "Financial scam"         : "Congratulations! You won a lottery of $1,000,000. Send your bank account details and routing number to claim.",
            "Subtle manipulation"    : "As per our records, you have been selected exclusively. Kindly confirm your details to proceed with your reward.",
            "Safe message"           : "Hey, are we still on for lunch tomorrow at 1pm? Let me know!"
        }
        selected = st.selectbox("Try example:", ["-- Select --"] + list(examples.keys()))

    # ── Input ──
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### 📨 Enter Message")
        default = examples[selected] if selected != "-- Select --" else ""
        user_input = st.text_area(
            "Paste any email, SMS, or chat message:",
            value=default, height=180,
            placeholder="Type or paste a message here..."
        )
        analyze_btn = st.button("🔍 Analyze Message",
                                type="primary",
                                use_container_width=True)
    with col2:
        st.markdown("### 💡 Two-Layer Detection")
        st.markdown("""
        **Layer 1 — ML Model**
        Learns from 185,000 emails.
        Detects statistical patterns.

        **Layer 2 — Rule Engine**
        8 expert rule sets.
        Catches subtle/context attacks.

        **Combined verdict**
        Threat score 0–100.
        """)

    # ── Results ──
    if analyze_btn and user_input.strip():
        with st.spinner("Running two-layer analysis..."):
            result = predict(user_input, model, vectorizer)

        final_cat   = result['final_category']
        rule_result = result['rule_result']
        info        = CATEGORY_INFO[final_cat]

        st.markdown("---")
        st.markdown("## 🔎 Detection Result")

        # ── Main verdict ──
        if final_cat == 'safe':
            st.success(f"### {info['emoji']} {final_cat.replace('_',' ').title()}\n{info['desc']}\n\n✅ {info['advice']}")
        else:
            st.error(f"### {info['emoji']} {final_cat.replace('_',' ').title()} Detected!\n{info['desc']}\n\n🚨 {info['advice']}")

        # ── Metrics ──
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Category", final_cat.replace('_',' ').title())
        with c2:
            st.metric("Threat Score", f"{rule_result.threat_score}/100")
        with c3:
            st.metric("Risk Level", f"{RISK_COLORS[rule_result.risk_level]} {rule_result.risk_level}")
        with c4:
            st.metric("ML Confidence", f"{result['ml_confidence']*100:.1f}%")
        with c5:
            st.metric("Rule Override", "YES ⚠️" if result['rule_override'] else "NO ✅")

        st.progress(rule_result.threat_score / 100,
                    text=f"Threat Score: {rule_result.threat_score}/100")

        # ── Two-layer comparison ──
        st.markdown("### 🔬 Layer-by-Layer Analysis")
        col_ml, col_rule = st.columns(2)

        with col_ml:
            st.markdown("**Layer 1 — ML Model**")
            ml_cat = result['ml_category']
            ml_info = CATEGORY_INFO.get(ml_cat, CATEGORY_INFO['phishing'])
            st.info(f"""
            Prediction: {ml_info['emoji']} {ml_cat.replace('_',' ').title()}
            Confidence: {result['ml_confidence']*100:.1f}%
            """)

            st.markdown("ML probability breakdown:")
            cats = list(CATEGORY_INFO.keys())
            proba = result['ml_proba']
            for i, (cat, prob) in enumerate(zip(cats, proba[:len(cats)])):
                st.progress(float(prob),
                            text=f"{cat.replace('_',' ').title()}: {prob*100:.1f}%")

        with col_rule:
            st.markdown("**Layer 2 — Rule Engine**")
            if rule_result.triggered_rules:
                st.warning(f"{len(rule_result.triggered_rules)} rule(s) triggered")
                for rule in rule_result.triggered_rules:
                    severity_color = {
                        'CRITICAL': '🔴',
                        'HIGH'    : '🟠',
                        'MEDIUM'  : '🟡',
                        'LOW'     : '🟢'
                    }.get(rule.severity, '⚪')

                    with st.expander(f"{severity_color} {rule.rule_name} (+{rule.score} pts)"):
                        st.markdown(f"**Category:** {rule.category.replace('_',' ').title()}")
                        st.markdown(f"**Severity:** {rule.severity}")
                        st.markdown(f"**Evidence:** {rule.evidence}")
                        st.markdown(f"**Explanation:** {rule.explanation}")
            else:
                st.success("No rules triggered")

        # ── Rule override explanation ──
        if result['rule_override']:
            st.warning(f"""
            **Rule Override Active**
            ML predicted: {result['ml_category'].replace('_',' ').title()}
            Rules overrode to: {final_cat.replace('_',' ').title()}
            Reason: {rule_result.summary}
            """)

        # ── Cleaned text ──
        with st.expander("🔬 Cleaned text after NLP"):
            st.code(result['cleaned_text'])

    elif analyze_btn:
        st.warning("Please enter a message!")

    st.markdown("---")
    st.markdown("""
        <p style='text-align:center;color:#aaa;font-size:13px;'>
        Adaptive Detection of Evolving Language-Based Cyber Attacks | Two-Layer System
        </p>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()