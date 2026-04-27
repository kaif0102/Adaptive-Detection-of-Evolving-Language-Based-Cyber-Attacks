# =============================================================
# preprocess.py
# Adaptive Detection of Evolving Language-Based Cyber Attacks
# FIXED VERSION — credential_theft class populated correctly
#               — all 6 datasets loading correctly
#               — 7 balanced categories
# =============================================================

import os
import sys
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, SPLITS_DIR,
    FINAL_DATASET, T1_TRAIN, T2A_DRIFT, T2B_TEST,
    RANDOM_STATE, CATEGORIES
)

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

# =============================================================
# KEYWORD LISTS
# =============================================================

URGENCY_WORDS = [
    'urgent', 'immediately', 'now', 'hurry', 'fast', 'quickly',
    'limited', 'expire', 'deadline', 'asap', 'right away',
    'instant', 'critical', 'emergency', 'act now', 'last chance',
    'time sensitive', 'within 24 hours', 'final notice'
]

FEAR_WORDS = [
    'blocked', 'suspended', 'terminated', 'closed', 'illegal',
    'lawsuit', 'arrested', 'virus', 'hacked', 'compromised',
    'stolen', 'fraud', 'unauthorized', 'suspicious', 'alert',
    'warning', 'danger', 'locked', 'deactivated', 'banned',
    'security breach', 'unusual activity'
]

AUTHORITY_WORDS = [
    'bank', 'rbi', 'sbi', 'hdfc', 'icici', 'axis',
    'government', 'police', 'irs', 'fbi', 'cbi',
    'ceo', 'manager', 'admin', 'administrator', 'official',
    'support', 'helpdesk', 'microsoft', 'apple', 'paypal',
    'amazon', 'netflix', 'google', 'it department',
    'security team', 'customer service', 'income tax'
]

GREED_WORDS = [
    'free', 'win', 'winner', 'prize', 'reward', 'bonus',
    'lottery', 'million', 'cash', 'money', 'earn',
    'investment', 'profit', 'guaranteed', 'offer',
    'discount', 'congratulation', 'selected', 'claim',
    'lucky', 'jackpot', 'giveaway', 'commission',
    'inheritance', 'unclaimed funds', 'transfer funds'
]

CREDENTIAL_WORDS = [
    'password', 'username', 'login', 'credential',
    'verify', 'verification', 'confirm', 'otp',
    'pin', 'ssn', 'credit card', 'account number',
    'cvv', 'expiry', 'bank detail', 'card detail',
    'authentication', 'sign in', 'log in', 'passcode',
    'security code', 'access code', 'secret'
]

LINK_WORDS = [
    'click', 'link', 'http', 'www', 'download',
    'attachment', 'open', 'visit', 'follow', 'tap',
    'access', 'install', 'exe', 'apk', 'zip',
    'update now', 'click here', 'tap here'
]

FINANCIAL_SCAM_WORDS = [
    'transfer funds', 'wire transfer', 'western union',
    'businessman', 'stuck abroad', 'stranded', 'help transfer',
    'commission', 'percentage', 'inheritance', 'estate',
    'deceased', 'next of kin', 'bitcoin', 'crypto',
    'investment opportunity', 'double your money',
    'gift card', 'itunes card', 'google play card'
]

MALWARE_WORDS = [
    'install app', 'download app', 'install apk', 'install the app',
    'click to install', 'download and install', 'install software',
    'reschedule delivery', 'package failed', 'delivery failed',
    'track your package', 'parcel notification', 'courier notice',
    'update your device', 'security update required',
    'scan qr code', 'download attachment', 'open attachment',
    'install attached', 'attached app', 'click here to install',
    'tap to install', 'download here', 'get the app',
    'install now', 'update now', 'device infected',
    'phone has virus', 'computer infected'
]

CREDENTIAL_PHRASES = [
    "share your otp", "send your otp", "provide your otp",
    "enter your password", "type your password",
    "confirm your password", "verify your account",
    "confirm your identity", "submit your credentials",
    "enter your pin", "share your pin", "send your pin",
    "provide your card details", "enter card number",
    "verify your card", "confirm your bank details",
    "update your login", "reset your password",
    "upload your credentials", "confirm your login"
]

PHISHING_PHRASES = [
    "verify your account", "click here to verify",
    "account will be suspended", "account has been locked",
    "unusual activity detected", "security alert",
    "confirm your details", "update your information",
    "your account is at risk", "immediate action required",
    "validate your account", "reactivate your account"
]

SUBTLE_PHRASES = [
    "as discussed", "to proceed", "to continue",
    "no rush but", "when you can", "kindly provide",
    "please confirm", "as per our records",
    "we noticed", "on behalf of"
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


# =============================================================
# STEP 1: Load all 6 datasets
# =============================================================

def load_datasets():
    print("=" * 55)
    print("STEP 1: Loading raw datasets")
    print("=" * 55)

    # CEAS_08
    ceas = pd.read_csv(os.path.join(RAW_DATA_DIR, "CEAS_08.csv"))
    ceas['text']  = ceas['subject'].fillna('') + ' ' + ceas['body'].fillna('')
    ceas['label'] = ceas['label'].astype(int)
    ceas = ceas[['text', 'label']]
    print(f"[1/6] CEAS_08          : {len(ceas):>7} rows")

    # phishing_email
    phish = pd.read_csv(os.path.join(RAW_DATA_DIR, "phishing_email.csv"))
    phish = phish.rename(columns={'text_combined': 'text'})
    phish['label'] = phish['label'].astype(int)
    phish = phish[['text', 'label']]
    print(f"[2/6] phishing_email   : {len(phish):>7} rows")

    # Enron
    enron = pd.read_csv(os.path.join(RAW_DATA_DIR, "Enron.csv"))
    enron['text']  = enron['subject'].fillna('') + ' ' + enron['body'].fillna('')
    enron['label'] = enron['label'].astype(int)
    enron = enron[['text', 'label']]
    print(f"[3/6] Enron            : {len(enron):>7} rows")

    # email_500k — sample 50k
    bulk = pd.read_csv(os.path.join(RAW_DATA_DIR, "email_dataset_500k.csv"))
    bulk = bulk.rename(columns={'msg': 'text'})
    bulk['label'] = bulk['label'].map({'spam': 1, 'ham': 0})
    bulk = bulk[['text', 'label']].dropna()
    bulk = bulk.sample(n=50000, random_state=RANDOM_STATE)
    print(f"[4/6] email_500k       : {len(bulk):>7} rows (sampled)")

    # phishing_urls
    try:
        urls = pd.read_csv(os.path.join(RAW_DATA_DIR, "phishing_urls.csv"))
        # Try common column names
        text_col = next((c for c in ['url','text','URL','Text'] if c in urls.columns), None)
        label_col = next((c for c in ['label','Label','is_phishing'] if c in urls.columns), None)
        if text_col and label_col:
            urls = urls.rename(columns={text_col: 'text', label_col: 'label'})
            urls['label'] = pd.to_numeric(urls['label'], errors='coerce').fillna(1).astype(int)
        else:
            urls['text']  = urls.iloc[:, 0].astype(str)
            urls['label'] = 1
        urls = urls[['text', 'label']]
        print(f"[5/6] phishing_urls    : {len(urls):>7} rows")
    except Exception as e:
        print(f"[5/6] phishing_urls    : SKIPPED ({e})")
        urls = pd.DataFrame({'text': [], 'label': []})

    # uci_sms_spam — columns: sms, label (0/1)
    try:
        sms = pd.read_csv(os.path.join(RAW_DATA_DIR, "uci_sms_spam.csv"))
        sms = sms.rename(columns={'sms': 'text'})
        sms['label'] = pd.to_numeric(sms['label'], errors='coerce').fillna(0).astype(int)
        sms = sms[['text', 'label']]
        print(f"[6/6] uci_sms_spam     : {len(sms):>7} rows")
    except Exception as e:
        print(f"[6/6] uci_sms_spam     : SKIPPED ({e})")
        sms = pd.DataFrame({'text': [], 'label': []})

    return ceas, phish, enron, bulk, urls, sms


# =============================================================
# STEP 2: Clean text
# =============================================================

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' urltoken ', text)
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words and len(w) > 2
    ]
    return ' '.join(tokens)


# =============================================================
# STEP 3: Assign multiclass labels — FIXED
#
# Priority order (highest → lowest):
#   6 credential_theft   — explicit OTP/password share request
#   5 malware_link       — install app / download / delivery scam
#   4 financial_scam     — money transfer / commission / abroad
#   3 authority_impers.  — impersonation without credential ask
#   2 urgency_manip.     — pure time pressure / threat
#   1 phishing           — generic deceptive email
#   0 safe               — label=0
# =============================================================

def assign_multiclass_label(text, binary_label):
    if binary_label == 0:
        return 0  # safe

    t = str(text).lower()

    # ── Score each category ──
    cred_phrase  = sum(3 for p in CREDENTIAL_PHRASES   if p in t)
    cred_word    = sum(1 for w in CREDENTIAL_WORDS     if w in t)
    malware      = sum(1 for w in MALWARE_WORDS        if w in t)
    financial    = sum(1 for w in FINANCIAL_SCAM_WORDS if w in t)
    greed        = sum(1 for w in GREED_WORDS          if w in t)
    authority    = sum(1 for w in AUTHORITY_WORDS      if w in t)
    urgency      = sum(1 for w in URGENCY_WORDS        if w in t)
    fear         = sum(1 for w in FEAR_WORDS           if w in t)
    phish_phrase = sum(2 for p in PHISHING_PHRASES     if p in t)
    link         = sum(1 for w in LINK_WORDS           if w in t)

    credential_score = cred_phrase + cred_word

    # ── Priority 1: Credential theft — explicit sharing request ──
    # Must have both a credential word AND a sharing action
    sharing_actions = ['share', 'send', 'provide', 'enter', 'submit',
                       'give', 'type', 'input', 'upload', 'submit']
    has_sharing = any(a in t for a in sharing_actions)

    if credential_score >= 3 and has_sharing:
        return 6  # credential_theft

    if cred_phrase >= 2:
        return 6  # credential_theft — strong phrase match

    # ── Priority 2: Malware / suspicious link — install/download ──
    if malware >= 2 or (malware >= 1 and link >= 2):
        return 5  # malware_suspicious_link

    # ── Priority 3: Financial scam — money/transfer/abroad ──
    if financial >= 2 or (financial >= 1 and greed >= 2):
        return 4  # financial_scam

    if greed >= 4:
        return 4  # financial_scam — heavy greed language

    # ── Priority 4: Authority impersonation ──
    if authority >= 3 and (fear >= 1 or urgency >= 1):
        return 3  # authority_impersonation

    # ── Priority 5: Urgency manipulation ──
    if urgency >= 3 and fear >= 2:
        return 2  # urgency_manipulation

    # ── Priority 6: General phishing ──
    scores = {
        1: phish_phrase + fear + (cred_word * 2),
        2: urgency * 1.5,
        3: authority * 1.5,
        4: (financial + greed) * 1.5,
        5: (malware + link) * 1.5,
        6: credential_score * 2,
    }

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return 1  # default phishing

    return best


# =============================================================
# STEP 4: Extract attack pattern features
# =============================================================

def extract_attack_features(df):
    print("\n" + "=" * 55)
    print("STEP 3: Extracting attack pattern features")
    print("=" * 55)

    df['obfuscated_attack'] = df['text'].apply(
        lambda t: _score_to_class(_count_matches(t, OBFUSCATION_PATTERNS))
    )
    df['mixed_signal'] = df['text'].apply(
        lambda t: _score_to_class(_count_matches(t, MIXED_SIGNAL_PATTERNS))
    )
    df['subtle_manipulation'] = df['text'].apply(
        lambda t: _score_to_class(_count_matches(t, SUBTLE_MANIPULATION_PATTERNS))
    )
    df['context_based_attack'] = df['text'].apply(
        lambda t: _score_to_class(_count_matches(t, CONTEXT_ATTACK_PATTERNS))
    )

    print("  Attack features extracted successfully")
    return df


# =============================================================
# STEP 5: Merge, clean, assign
# =============================================================

def merge_and_clean(ceas, phish, enron, bulk, urls, sms):
    print("\n" + "=" * 55)
    print("STEP 2: Merging all datasets")
    print("=" * 55)

    df = pd.concat([ceas, phish, enron, bulk, urls, sms], ignore_index=True)
    print(f"Total rows after merge    : {len(df)}")

    df = df.dropna(subset=['text', 'label'])
    print(f"After removing nulls      : {len(df)}")

    df = df.drop_duplicates(subset=['text'])
    print(f"After removing duplicates : {len(df)}")

    df = df[df['text'].str.strip() != '']
    print(f"After removing empty text : {len(df)}")

    # Extract attack features on RAW text
    df = extract_attack_features(df)

    print("\n" + "=" * 55)
    print("STEP 4: Cleaning text...")
    print("=" * 55)
    df['text'] = df['text'].apply(clean_text)
    df = df[df['text'].str.strip() != '']
    print(f"After text cleaning       : {len(df)}")

    print("\n" + "=" * 55)
    print("STEP 5: Assigning multiclass labels")
    print("=" * 55)

    df['category'] = df.apply(
        lambda row: assign_multiclass_label(row['text'], row['label']),
        axis=1
    )

    category_names = {
        0: 'safe',
        1: 'phishing',
        2: 'urgency_manipulation',
        3: 'authority_impersonation',
        4: 'financial_scam',
        5: 'malware_suspicious_link',
        6: 'credential_theft'
    }

    print("\nMulticlass label distribution:")
    for cat_id, cat_name in category_names.items():
        count = (df['category'] == cat_id).sum()
        pct   = count / len(df) * 100
        bar   = '█' * int(pct / 2)
        print(f"  {cat_id} - {cat_name:<28}: {count:>7} ({pct:5.1f}%) {bar}")

    return df


# =============================================================
# STEP 6: Save
# =============================================================

def save_final_dataset(df):
    print("\n" + "=" * 55)
    print("STEP 6: Saving final dataset")
    print("=" * 55)

    attack_cols = ['obfuscated_attack', 'mixed_signal',
                   'subtle_manipulation', 'context_based_attack']
    final = df[['text', 'label', 'category'] + attack_cols].copy()

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    final.to_csv(FINAL_DATASET, index=False)
    print(f"Saved → data/processed/final_clean_dataset.csv")
    print(f"Total rows : {len(final)}")
    print(f"Columns    : {list(final.columns)}")
    return final


# =============================================================
# STEP 7: Create splits
# =============================================================

def create_splits(df):
    print("\n" + "=" * 55)
    print("STEP 7: Creating T1 / T2a / T2b splits")
    print("=" * 55)

    T1, temp = train_test_split(
        df, test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df['category']
    )
    T2a, T2b = train_test_split(
        temp, test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp['category']
    )

    os.makedirs(SPLITS_DIR, exist_ok=True)
    T1.to_csv(T1_TRAIN,   index=False)
    T2a.to_csv(T2A_DRIFT, index=False)
    T2b.to_csv(T2B_TEST,  index=False)

    print(f"T1  (train) : {len(T1):>7} rows → T1_train.csv")
    print(f"T2a (drift) : {len(T2a):>7} rows → T2a_drift.csv")
    print(f"T2b (test)  : {len(T2b):>7} rows → T2b_test.csv")
    print(f"Columns     : {list(T1.columns)}")
    return T1, T2a, T2b


# =============================================================
# MAIN
# =============================================================

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  PREPROCESS.PY — FIXED VERSION")
    print("=" * 55 + "\n")

    ceas, phish, enron, bulk, urls, sms = load_datasets()
    df = merge_and_clean(ceas, phish, enron, bulk, urls, sms)
    final = save_final_dataset(df)
    T1, T2a, T2b = create_splits(final)

    print("\n" + "=" * 55)
    print("  PREPROCESS.PY COMPLETE!")
    print("=" * 55 + "\n")