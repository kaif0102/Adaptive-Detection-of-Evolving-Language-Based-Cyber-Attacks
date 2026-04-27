# =============================================================
# feature_engineering.py
# FIXED — 8 psych + 4 attack = 12 extra features
#         matches train_model.py exactly
# =============================================================

import os
import sys
import re
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    FINAL_DATASET, T1_TRAIN, T2A_DRIFT, T2B_TEST,
    VECTORIZER_PATH, MODELS_DIR, MAX_FEATURES, RANDOM_STATE
)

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
    if not isinstance(text, str) or text.strip() == '':
        return 0
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))


def _score_to_class(count):
    if count == 0:   return 0
    elif count <= 2: return 1
    elif count <= 4: return 2
    else:            return 3


def extract_psych_features(texts):
    """8 psychological features — matches train_model.py exactly."""
    print("  Extracting psychological features (8)...")
    features = []
    for text in texts:
        t = str(text).lower()
        phrase_score = sum(2 for p in PHISHING_PHRASES      if p in t)
        subtle_score = sum(1 for p in SUBTLE_ATTACK_PHRASES if p in t)
        urgency    = sum(1 for w in URGENCY_WORDS    if w in t)
        fear       = sum(1 for w in FEAR_WORDS       if w in t)
        authority  = sum(1 for w in AUTHORITY_WORDS  if w in t)
        greed      = sum(1 for w in GREED_WORDS      if w in t)
        credential = sum(1 for w in CREDENTIAL_WORDS if w in t)
        link       = sum(1 for w in LINK_WORDS       if w in t)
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
    """4 attack pattern features (0–3) — matches train_model.py exactly."""
    print("  Extracting attack pattern features (4)...")
    features = []
    for text in texts:
        features.append([
            _score_to_class(_count_matches(text, OBFUSCATION_PATTERNS)),
            _score_to_class(_count_matches(text, MIXED_SIGNAL_PATTERNS)),
            _score_to_class(_count_matches(text, SUBTLE_MANIPULATION_PATTERNS)),
            _score_to_class(_count_matches(text, CONTEXT_ATTACK_PATTERNS)),
        ])
    return np.array(features)


def build_tfidf(train_texts, max_features=MAX_FEATURES):
    print(f"  Training TF-IDF (max_features={max_features})...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    vectorizer.fit(train_texts)
    return vectorizer


def combine_features(tfidf_matrix, psych_matrix, attack_matrix):
    """TF-IDF + psych(×10) + attack → (n, MAX_FEATURES+12)"""
    return hstack([
        tfidf_matrix,
        csr_matrix(psych_matrix * 10),
        csr_matrix(attack_matrix)
    ])


def process_all_splits():
    print("=" * 55)
    print("STEP 1: Loading datasets")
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
    print("STEP 2: Building TF-IDF vectorizer on T1 only")
    print("=" * 55)

    vectorizer = build_tfidf(df_T1['text'])
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"  Vectorizer saved → models/vectorizer.pkl")
    print(f"  Vocabulary size  : {len(vectorizer.vocabulary_)}")

    print("\n" + "=" * 55)
    print("STEP 3: Extracting all features")
    print("=" * 55)

    results = {}
    for name, df in [("T1", df_T1), ("T2a", df_T2a), ("T2b", df_T2b)]:
        print(f"\n  Processing {name}...")
        tfidf  = vectorizer.transform(df['text'])
        psych  = extract_psych_features(df['text'])
        attack = extract_attack_pattern_features(df['text'])
        combined = combine_features(tfidf, psych, attack)
        print(f"    Combined shape : {combined.shape}")
        results[name] = {
            'X': combined, 'y': df['label'].values,
            'psych': psych, 'attack': attack
        }

    return results, vectorizer


def show_feature_analysis(results):
    print("\n" + "=" * 55)
    print("STEP 4: Feature Analysis")
    print("=" * 55)
    for name, data in results.items():
        p = data['psych']
        a = data['attack']
        print(f"\n  {name} — Psychological averages:")
        labels = ['Credential(×5)','Authority','Link',
                  'Phrase(×4)','Subtle(×2)','Fear','Urgency','Greed']
        for i, lbl in enumerate(labels):
            print(f"    {lbl:<20}: {p[:, i].mean():.4f}")
        print(f"\n  {name} — Attack pattern averages (0–3):")
        for i, lbl in enumerate(['Obfuscated','Mixed Signal',
                                  'Subtle Manip.','Context']):
            print(f"    {lbl:<20}: {a[:, i].mean():.4f}")


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  FEATURE_ENGINEERING.PY — STARTING")
    print("=" * 55 + "\n")

    results, vectorizer = process_all_splits()
    show_feature_analysis(results)

    print("\n" + "=" * 55)
    print("  FEATURE_ENGINEERING.PY COMPLETE!")
    print("  Feature matrix: TF-IDF + 8 psych(×10) + 4 attack = MAX_FEATURES+12")
    print("=" * 55 + "\n")