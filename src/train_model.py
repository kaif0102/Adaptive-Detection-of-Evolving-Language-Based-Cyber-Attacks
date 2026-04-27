# =============================================================
# train_model.py
# FIXED — Logistic Regression convergence error fixed
#       — 7 categories including credential_theft
#       — feature pipeline matches feature_engineering.py
# =============================================================

import os
import sys
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model       import LogisticRegression
from sklearn.ensemble           import RandomForestClassifier
from sklearn.preprocessing      import LabelEncoder
from sklearn.metrics            import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    T1_TRAIN, T2B_TEST, MODELS_DIR,
    MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
    REPORTS_DIR, MAX_FEATURES, RANDOM_STATE
)

CATEGORY_NAMES = [
    'safe', 'phishing', 'urgency_manipulation',
    'authority_impersonation', 'financial_scam',
    'malware_suspicious_link', 'credential_theft'
]

# ── Keyword lists (same as feature_engineering.py) ──
URGENCY_WORDS    = ['urgent','immediately','now','hurry','fast','quickly','limited',
                    'expire','deadline','asap','instant','critical','emergency',
                    'act now','last chance','final notice']
FEAR_WORDS       = ['blocked','suspended','terminated','closed','illegal','lawsuit',
                    'arrested','virus','hacked','compromised','stolen','fraud',
                    'unauthorized','suspicious','alert','warning','danger','locked']
AUTHORITY_WORDS  = ['bank','rbi','sbi','hdfc','icici','government','police','irs',
                    'fbi','ceo','manager','admin','official','support','helpdesk',
                    'microsoft','apple','paypal','amazon','netflix','google',
                    'security team','it department','income tax']
GREED_WORDS      = ['free','win','winner','prize','reward','bonus','lottery','million',
                    'cash','money','earn','investment','profit','guaranteed','offer',
                    'discount','congratulation','selected','commission','inheritance',
                    'transfer funds','unclaimed','claim now']
CREDENTIAL_WORDS = ['password','username','login','credential','verify','verification',
                    'confirm','otp','pin','ssn','credit card','account number','cvv',
                    'expiry','bank detail','card detail','authentication','passcode',
                    'security code','access code','secret']
LINK_WORDS       = ['click','link','http','www','download','attachment','open','visit',
                    'follow','tap','access','install','exe','apk','zip','update now']
PHISHING_PHRASES = [
    "verify your account","click here to verify","account will be suspended",
    "confirm your details","update your information","immediate action required",
    "validate your account","confirm your login","upload your credentials",
    "enter your password","provide your otp","share your otp"
]
SUBTLE_ATTACK_PHRASES = [
    "as discussed","to proceed","to continue","no rush but","when you can",
    "kindly provide","please confirm","as per our records","on behalf of"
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
    r'\b(bank|paypal|amazon|apple).{0,20}(verify|login|secure)\b',
]
SUBTLE_MANIPULATION_PATTERNS = [
    r'\b(you have been selected|specially chosen|exclusive offer)\b',
    r'\b(as a valued|dear customer|dear friend|dear member)\b',
    r'\b(just for you|you deserve|congratulations)\b',
    r'\b(only a few left|running out|almost gone)\b',
    r'\b(as per our records|our system (detected|noticed))\b',
    r'\b(on behalf of|authorized by|in partnership with)\b',
    r'\b(no strings attached|completely free|risk.?free)\b',
]
CONTEXT_ATTACK_PATTERNS = [
    r'\b(wire transfer|bank (transfer|account)|routing number|swift code)\b',
    r'\b(irs|tax refund|tax return|stimulus|government (grant|payment))\b',
    r'\b(legal action|lawsuit|court order|warrant|law enforcement)\b',
    r'\b(arrest|detained|penalty|fine|violation)\b',
    r'\b(covid|pandemic|vaccine|health (alert|warning|crisis))\b',
    r'\b(medical (record|bill|emergency)|insurance (claim|expired))\b',
    r'\b(job offer|hiring|employment|hr department|payroll)\b',
    r'\b(remote work|work from home|salary|interview)\b',
    r'\b(natural disaster|flood|earthquake|relief (fund|payment))\b',
    r'\b(charity|nonprofit|humanitarian|emergency fund)\b',
]


def _count_matches(text, patterns):
    if not isinstance(text, str) or not text.strip():
        return 0
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))


def _score_to_class(count):
    if count == 0:   return 0
    elif count <= 2: return 1
    elif count <= 4: return 2
    else:            return 3


def extract_psych_features(texts):
    features = []
    for text in texts:
        t = str(text).lower()
        phrase_score = sum(2 for p in PHISHING_PHRASES      if p in t)
        subtle_score = sum(1 for p in SUBTLE_ATTACK_PHRASES if p in t)
        credential   = sum(1 for w in CREDENTIAL_WORDS if w in t)
        authority    = sum(1 for w in AUTHORITY_WORDS  if w in t)
        link         = sum(1 for w in LINK_WORDS       if w in t)
        fear         = sum(1 for w in FEAR_WORDS       if w in t)
        urgency      = sum(1 for w in URGENCY_WORDS    if w in t)
        greed        = sum(1 for w in GREED_WORDS      if w in t)
        credential   *= 5
        phrase_score *= 4
        subtle_score *= 2
        features.append([
            credential, authority, link,
            phrase_score, subtle_score,
            fear, urgency, greed
        ])
    return np.array(features)


def extract_attack_pattern_features(texts):
    features = []
    for text in texts:
        features.append([
            _score_to_class(_count_matches(text, OBFUSCATION_PATTERNS)),
            _score_to_class(_count_matches(text, MIXED_SIGNAL_PATTERNS)),
            _score_to_class(_count_matches(text, SUBTLE_MANIPULATION_PATTERNS)),
            _score_to_class(_count_matches(text, CONTEXT_ATTACK_PATTERNS)),
        ])
    return np.array(features)


def build_features(texts, vectorizer, fit=False):
    """TF-IDF + psych(×10) + attack → (n, MAX_FEATURES+12)"""
    if fit:
        tfidf = vectorizer.fit_transform(texts)
    else:
        tfidf = vectorizer.transform(texts)
    psych  = extract_psych_features(texts)
    attack = extract_attack_pattern_features(texts)
    return hstack([tfidf, csr_matrix(psych * 10), csr_matrix(attack)])


def plot_confusion_matrix(cm, model_name, labels):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, f'confusion_matrix_{model_name}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred,    average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred,        average='weighted', zero_division=0)

    print(f"\n  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")

    labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    print(classification_report(
        y_test, y_pred,
        labels=labels,
        target_names=[CATEGORY_NAMES[i] for i in labels],
        zero_division=0
    ))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plot_confusion_matrix(cm, model_name, [CATEGORY_NAMES[i] for i in labels])

    return {'model': model_name,
            'accuracy': round(acc, 4), 'precision': round(prec, 4),
            'recall':   round(rec, 4), 'f1_score':  round(f1,   4)}


def train_models(X_train, y_train, class_weights):
    models = {}

    # ── Logistic Regression — FIXED convergence ──
    print("\n  Training Logistic Regression...")
    lr = LogisticRegression(
        max_iter=500,          
        solver='saga',          # best for large sparse data
        tol=0.01,               # relaxed tolerance
        C=1.0,
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        # n_jobs=-1
    )
    lr.fit(X_train, y_train)
    models['LogisticRegression'] = lr
    print("  Logistic Regression trained!")

    # ── Random Forest ──
    print("\n  Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,       # increased for better accuracy
        max_depth=None,
        min_samples_leaf=2,
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf
    print("  Random Forest trained!")

    return models


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  TRAIN_MODEL.PY — FIXED VERSION")
    print("=" * 55)

    print("\n" + "=" * 55)
    print("STEP 1: Loading data")
    print("=" * 55)
    df_train = pd.read_csv(T1_TRAIN)
    df_test  = pd.read_csv(T2B_TEST)
    df_train['text'] = df_train['text'].fillna('')
    df_test['text']  = df_test['text'].fillna('')

    X_train_texts = df_train['text'].values
    y_train       = df_train['category'].values
    X_test_texts  = df_test['text'].values
    y_test        = df_test['category'].values

    print(f"  Train : {len(X_train_texts)} rows")
    print(f"  Test  : {len(X_test_texts)} rows")
    print(f"  Classes present: {sorted(np.unique(y_train))}")

    print("\n" + "=" * 55)
    print("STEP 2: Building features")
    print("=" * 55)
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2, max_df=0.95,
        sublinear_tf=True
    )
    X_train = build_features(X_train_texts, vectorizer, fit=True)
    X_test  = build_features(X_test_texts,  vectorizer, fit=False)
    print(f"  Train shape : {X_train.shape}")
    print(f"  Test  shape : {X_test.shape}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"  Vectorizer saved → models/vectorizer.pkl")

    print("\n" + "=" * 55)
    print("STEP 3: Label encoding + class weights")
    print("=" * 55)
    le = LabelEncoder()
    le.fit(list(range(len(CATEGORY_NAMES))))
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"  Classes: {list(le.classes_)}")

    classes       = np.unique(y_train)
    weights       = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))
    # Cap maximum weight at 15 to prevent overfitting on tiny classes
    MAX_WEIGHT = 15.0
    class_weights = {k: min(v, MAX_WEIGHT) for k, v in class_weights.items()}

    print("\n  Class weights:")
    for cid, w in class_weights.items():
        name = CATEGORY_NAMES[cid] if cid < len(CATEGORY_NAMES) else str(cid)
        print(f"    {name:<28}: {w:.4f}")

    print("\n" + "=" * 55)
    print("STEP 4: Training models")
    print("=" * 55)
    models = train_models(X_train, y_train, class_weights)

    print("\n" + "=" * 55)
    print("STEP 5: Evaluation on T2b")
    print("=" * 55)
    all_metrics = []
    best_model, best_f1, best_name = None, 0, ''

    for model_name, model in models.items():
        print(f"\n  --- {model_name} ---")
        metrics = evaluate_model(model, X_test, y_test, model_name)
        all_metrics.append(metrics)
        if metrics['f1_score'] > best_f1:
            best_f1, best_model, best_name = metrics['f1_score'], model, model_name

    print("\n" + "=" * 55)
    print("STEP 6: Saving best model")
    print("=" * 55)
    joblib.dump(best_model, MODEL_PATH)
    print(f"  Best model : {best_name} (F1={best_f1:.4f})")
    print(f"  Saved      → models/model.pkl")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, 'metrics.json'), 'w') as f:
        json.dump({'best_model': best_name, 'best_f1': best_f1,
                   'all_metrics': all_metrics}, f, indent=4)
    print(f"  Metrics    → outputs/reports/metrics.json")

    print("\n" + "=" * 55)
    print("  TRAIN_MODEL.PY COMPLETE!")
    print(f"  Feature matrix: TF-IDF + 8 psych(×10) + 4 attack = MAX_FEATURES+12")
    print("=" * 55 + "\n")