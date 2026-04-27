import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
RAW_DATA_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SPLITS_DIR         = os.path.join(BASE_DIR, "data", "splits")

# Model paths
MODELS_DIR         = os.path.join(BASE_DIR, "models")
MODEL_PATH         = os.path.join(MODELS_DIR, "model.pkl")
VECTORIZER_PATH    = os.path.join(MODELS_DIR, "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

# Output paths
REPORTS_DIR        = os.path.join(BASE_DIR, "outputs", "reports")
SCREENSHOTS_DIR    = os.path.join(BASE_DIR, "outputs", "screenshots")

# Dataset filenames
FINAL_DATASET      = os.path.join(PROCESSED_DATA_DIR, "final_clean_dataset.csv")
T1_TRAIN           = os.path.join(SPLITS_DIR, "T1_train.csv")
T2A_DRIFT          = os.path.join(SPLITS_DIR, "T2a_drift.csv")
T2B_TEST           = os.path.join(SPLITS_DIR, "T2b_test.csv")

# Attack categories (6 classes)
CATEGORIES = [
    "safe",
    "phishing",
    "urgency_manipulation",
    "authority_impersonation",
    "financial_scam",
    "malware_suspicious_link"
]

# Model parameters
RANDOM_STATE = 42
TEST_SIZE    = 0.2
MAX_FEATURES = 10000