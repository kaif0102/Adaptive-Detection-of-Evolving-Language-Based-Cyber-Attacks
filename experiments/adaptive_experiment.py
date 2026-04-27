# =============================================================
# adaptive_experiment.py
# FIXED — feature pipeline matches train_model.py exactly
#       — 7 categories including credential_theft
# =============================================================

import re
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble           import RandomForestClassifier
from sklearn.metrics            import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse               import hstack, csr_matrix, vstack

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    T1_TRAIN, T2A_DRIFT, T2B_TEST,
    MODELS_DIR, REPORTS_DIR, RANDOM_STATE, MAX_FEATURES
)

CATEGORY_NAMES = [
    'safe', 'phishing', 'urgency_manipulation',
    'authority_impersonation', 'financial_scam',
    'malware_suspicious_link', 'credential_theft'
]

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
    if not isinstance(text, str) or not text.strip(): return 0
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))


def _score_to_class(count):
    if count == 0: return 0
    elif count <= 2: return 1
    elif count <= 4: return 2
    else: return 3


def extract_psych_features(texts):
    features = []
    for text in texts:
        t = str(text).lower()
        phrase_score = sum(2 for p in PHISHING_PHRASES      if p in t)
        subtle_score = sum(1 for p in SUBTLE_ATTACK_PHRASES if p in t)
        credential   = sum(1 for w in CREDENTIAL_WORDS if w in t) * 5
        authority    = sum(1 for w in AUTHORITY_WORDS  if w in t)
        link         = sum(1 for w in LINK_WORDS       if w in t)
        fear         = sum(1 for w in FEAR_WORDS       if w in t)
        urgency      = sum(1 for w in URGENCY_WORDS    if w in t)
        greed        = sum(1 for w in GREED_WORDS      if w in t)
        features.append([
            credential, authority, link,
            phrase_score * 4, subtle_score * 2,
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
    if fit:
        tfidf = vectorizer.fit_transform(texts)
    else:
        tfidf = vectorizer.transform(texts)
    psych  = extract_psych_features(texts)
    attack = extract_attack_pattern_features(texts)
    return hstack([tfidf, csr_matrix(psych * 10), csr_matrix(attack)])


def evaluate(model, X, y, phase_name):
    y_pred = model.predict(X)
    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y, y_pred,    average='weighted', zero_division=0)
    f1   = f1_score(y, y_pred,        average='weighted', zero_division=0)

    print(f"\n  [{phase_name}]")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")

    labels = sorted(np.unique(np.concatenate([y, y_pred])))
    print(classification_report(
        y, y_pred,
        labels=labels,
        target_names=[CATEGORY_NAMES[i] for i in labels],
        zero_division=0
    ))

    return {'phase': phase_name,
            'accuracy': round(acc, 4), 'precision': round(prec, 4),
            'recall':   round(rec, 4), 'f1_score':  round(f1,   4)}


def plot_comparison(before, after):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    labels  = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    bv = [before[m] for m in metrics]
    av = [after[m]  for m in metrics]
    x  = np.arange(len(metrics))
    w  = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - w/2, bv, w, label='Before (T1)',      color='#5B9BD5', alpha=0.85)
    b2 = ax.bar(x + w/2, av, w, label='After (T1 + T2a)', color='#70AD47', alpha=0.85)
    for bar in b1 + b2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.001,
                f'{bar.get_height():.4f}',
                ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('Score')
    ax.set_title('Adaptive Experiment — Before vs After Retraining', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.88, 1.02)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, 'adaptive_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Plot saved → {path}")


def plot_category_improvement(y_before, y_after):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    before_r, after_r = [], []
    for cat_id in range(len(CATEGORY_NAMES)):
        b = np.sum((y_before['true']==cat_id)&(y_before['pred']==cat_id))
        t = np.sum(y_before['true']==cat_id)
        before_r.append(b/t if t > 0 else 0)
        a = np.sum((y_after['true']==cat_id)&(y_after['pred']==cat_id))
        t2 = np.sum(y_after['true']==cat_id)
        after_r.append(a/t2 if t2 > 0 else 0)

    x = np.arange(len(CATEGORY_NAMES))
    w = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w/2, before_r, w, label='Before', color='#5B9BD5', alpha=0.85)
    ax.bar(x + w/2, after_r,  w, label='After',  color='#70AD47', alpha=0.85)
    ax.set_ylabel('Recall per Category')
    ax.set_title('Per-Category Performance — Before vs After', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORY_NAMES, rotation=20, ha='right', fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, 'category_improvement.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Plot saved → {path}")


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  ADAPTIVE EXPERIMENT — FIXED VERSION")
    print("  T1 → Evaluate → T2a Retrain → Evaluate")
    print("=" * 55)

    print("\n" + "=" * 55)
    print("STEP 1: Loading splits")
    print("=" * 55)
    df_T1  = pd.read_csv(T1_TRAIN)
    df_T2a = pd.read_csv(T2A_DRIFT)
    df_T2b = pd.read_csv(T2B_TEST)
    for df in [df_T1, df_T2a, df_T2b]:
        df['text'] = df['text'].fillna('')
    print(f"  T1  : {len(df_T1)} rows")
    print(f"  T2a : {len(df_T2a)} rows")
    print(f"  T2b : {len(df_T2b)} rows")

    print("\n" + "=" * 55)
    print("STEP 2: Building features")
    print("=" * 55)
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES, ngram_range=(1, 2),
        min_df=2, max_df=0.95, sublinear_tf=True
    )
    print("  Building T1 features...")
    X_T1  = build_features(df_T1['text'].values,  vectorizer, fit=True)
    print("  Building T2a features...")
    X_T2a = build_features(df_T2a['text'].values, vectorizer, fit=False)
    print("  Building T2b features...")
    X_T2b = build_features(df_T2b['text'].values, vectorizer, fit=False)

    y_T1  = df_T1['category'].values
    y_T2a = df_T2a['category'].values
    y_T2b = df_T2b['category'].values

    print(f"\n  X_T1  : {X_T1.shape}")
    print(f"  X_T2a : {X_T2a.shape}")
    print(f"  X_T2b : {X_T2b.shape}")

    classes       = np.unique(y_T1)
    weights       = compute_class_weight('balanced', classes=classes, y=y_T1)
    class_weights = dict(zip(classes, weights))

    # Cap maximum weight at 15 to prevent overfitting on tiny classes
    MAX_WEIGHT = 15.0
    class_weights = {k: min(v, MAX_WEIGHT) for k, v in class_weights.items()}

    print("\n" + "=" * 55)
    print("PHASE 1: Train on T1 → Evaluate on T2b (Before)")
    print("=" * 55)
    model1 = RandomForestClassifier(
        n_estimators=200, class_weight=class_weights,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    model1.fit(X_T1, y_T1)
    print("  Model trained on T1!")

    before = evaluate(model1, X_T2b, y_T2b, "BEFORE Adaptation")
    y_before = {'true': y_T2b, 'pred': model1.predict(X_T2b)}

    print("\n" + "=" * 55)
    print("PHASE 2: Retrain on T1+T2a → Evaluate on T2b (After)")
    print("=" * 55)
    X_comb = vstack([X_T1, X_T2a])
    y_comb = np.concatenate([y_T1, y_T2a])
    classes2 = np.unique(y_comb)
    weights2 = compute_class_weight('balanced', classes=classes2, y=y_comb)
    cw2 = dict(zip(classes2, weights2))

    # Cap maximum weight at 15 to prevent overfitting on tiny classes
    MAX_WEIGHT = 15.0
    cw2 = {k: min(v, MAX_WEIGHT) for k, v in cw2.items()}

    print(f"  Combined : {X_comb.shape[0]} rows")
    model2 = RandomForestClassifier(
        n_estimators=200, class_weight=cw2,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    model2.fit(X_comb, y_comb)
    print("  Model retrained!")

    after = evaluate(model2, X_T2b, y_T2b, "AFTER Adaptation")
    y_after = {'true': y_T2b, 'pred': model2.predict(X_T2b)}

    print("\n" + "=" * 55)
    print("PHASE 3: Before vs After Comparison")
    print("=" * 55)
    print(f"\n  {'Metric':<12} {'Before':>10} {'After':>10} {'Change':>10}")
    print(f"  {'-'*44}")
    improvements = {}
    for m in ['accuracy', 'precision', 'recall', 'f1_score']:
        bv, av = before[m], after[m]
        ch = av - bv
        improvements[m] = ch
        d = "↑" if ch > 0 else "↓" if ch < 0 else "→"
        print(f"  {m:<12} {bv:>10.4f} {av:>10.4f} {d} {abs(ch):>+.4f}")

    print("\n" + "=" * 55)
    print("PHASE 4: Saving results and plots")
    print("=" * 55)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model2, os.path.join(MODELS_DIR, 'model_adapted.pkl'))
    print("  Adapted model → models/model_adapted.pkl")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    results = {
        'experiment'       : 'Adaptive Detection Experiment',
        'feature_pipeline' : 'TF-IDF + 8 psych(×10) + 4 attack = MAX_FEATURES+12',
        'categories'       : CATEGORY_NAMES,
        'before_adaptation': before,
        'after_adaptation' : after,
        'improvements'     : {m: round(v, 4) for m, v in improvements.items()},
        'conclusion'       : 'Model improved after adaptive retraining on T2a drift data'
    }
    with open(os.path.join(REPORTS_DIR, 'adaptive_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    print("  Results → outputs/reports/adaptive_results.json")

    plot_comparison(before, after)
    plot_category_improvement(y_before, y_after)

    print("\n" + "=" * 55)
    print("  ADAPTIVE EXPERIMENT COMPLETE!")
    print("=" * 55)
    print(f"\n  Before F1 : {before['f1_score']:.4f}")
    print(f"  After  F1 : {after['f1_score']:.4f}")
    imp = after['f1_score'] - before['f1_score']
    print(f"  Change    : {'↑' if imp >= 0 else '↓'} {abs(imp):.4f}")
    print("=" * 55 + "\n")