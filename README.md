# Adaptive Detection of Evolving Language-Based Cyber Attacks Using NLP and Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-98.18%25-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

A two-layer adaptive cybersecurity detection system that classifies text messages
(email, SMS, chat) into **7 social engineering attack categories** using Natural
Language Processing and Machine Learning.

The system combines:
- **Layer 1** — Random Forest ML classifier (98.18% accuracy)
- **Layer 2** — 9-rule expert rule engine (catches subtle/obfuscated attacks)
- **Decision Combiner** — Threat score 0-100 with rule override capability

> B.Tech Final Year Project | Usha Martin University, Ranchi | 2025-2026
> Submitted by: Mohammad Kaif

---

## Attack Categories Detected

| Class | Category                  | Description                                      |
|-------|---------------------------|--------------------------------------------------|
| 0     | Safe                      | Legitimate, non-malicious messages               |
| 1     | Phishing                  | General deceptive messages with fear/credential  |
| 2     | Urgency Manipulation      | Time pressure + threat of loss tactics           |
| 3     | Authority Impersonation   | Fake bank/govt/tech entity messages              |
| 4     | Financial Scam            | Money transfer, lottery, commission fraud        |
| 5     | Malware/Suspicious Link   | Install app, delivery failed, download scams     |
| 6     | Credential Theft          | OTP/password/PIN sharing requests               |

---

## Key Results

| Metric    | Before Adaptation | After Adaptation | Improvement |
|-----------|-------------------|------------------|-------------|
| Accuracy  | 97.65%            | 98.18%           | +0.53%      |
| Precision | 97.64%            | 98.18%           | +0.54%      |
| Recall    | 97.65%            | 98.18%           | +0.53%      |
| F1 Score  | 0.9763            | 0.9818           | +0.0055     |

---

## Project Structure

```
Adaptive-Detection-of-Evolving-Language-Based-Cyber-Attacks/
|
|-- data/
|   |-- raw/                        # Original CSV datasets (place here)
|   |   |-- CEAS_08.csv
|   |   |-- phishing_email.csv
|   |   |-- Enron.csv
|   |   |-- email_dataset_500k.csv
|   |   |-- phishing_urls.csv
|   |   |-- uci_sms_spam.csv
|   |
|   |-- processed/
|   |   |-- final_clean_dataset.csv  # 197,909 rows, 7-class labels
|   |
|   |-- splits/
|       |-- T1_train.csv             # 70% = 138,536 rows (initial training)
|       |-- T2a_drift.csv            # 15% = 29,686 rows  (drift simulation)
|       |-- T2b_test.csv             # 15% = 29,687 rows  (held-out test)
|
|-- src/
|   |-- preprocess.py               # Data loading, cleaning, label assignment
|   |-- feature_engineering.py      # TF-IDF + psychological + attack features
|   |-- train_model.py              # Model training, evaluation, saving
|   |-- rules_engine.py             # 9-rule expert detection engine
|
|-- experiments/
|   |-- adaptive_experiment.py      # T1->T2b (before) vs T1+T2a->T2b (after)
|
|-- models/
|   |-- model.pkl                   # Trained Random Forest
|   |-- vectorizer.pkl              # TF-IDF vectorizer (fitted on T1)
|   |-- label_encoder.pkl           # Integer-to-category name mapping
|   |-- model_adapted.pkl           # Retrained on T1+T2a
|
|-- app/
|   |-- app.py                      # Streamlit web application
|
|-- outputs/
|   |-- reports/
|       |-- metrics.json            # Model evaluation metrics
|       |-- confusion_matrix.png    # Confusion matrix plot
|       |-- adaptive_comparison.png # Before vs After bar chart
|
|-- config.py                       # Centralized paths and hyperparameters
|-- setup_nltk.py                   # NLTK data downloader
|-- requirements.txt                # Python dependencies
|-- README.md                       # This file
|-- .gitignore                      # Git ignore rules
```

---

## Installation

### Step 1 — Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Adaptive-Detection-Cyber-Attacks-NLP.git
cd Adaptive-Detection-Cyber-Attacks-NLP
```

### Step 2 — Create Virtual Environment

**Windows (PowerShell):**
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download NLTK Data
```bash
python setup_nltk.py
```

---

## Dataset Setup

Download the following datasets and place them in `data/raw/`:

| File                    | Source                                                                 |
|-------------------------|------------------------------------------------------------------------|
| CEAS_08.csv             | Kaggle — search "CEAS 08 phishing email"                               |
| phishing_email.csv      | kaggle.com/datasets/naserabdullahalam/phishing-email-dataset           |
| Enron.csv               | kaggle.com/datasets/wcukierski/enron-email-dataset                     |
| email_dataset_500k.csv  | kaggle.com/datasets/gmorinan/phishing-email-dataset-500k               |
| phishing_urls.csv       | huggingface.co/datasets/pirocheto/phishing-url                        |
| uci_sms_spam.csv        | huggingface.co/datasets/ucirvine/sms_spam                             |

### Download from Hugging Face (Python):
```python
from datasets import load_dataset

# SMS spam
ds = load_dataset("ucirvine/sms_spam")
ds["train"].to_csv("data/raw/uci_sms_spam.csv", index=False)

# Phishing URLs
ds = load_dataset("pirocheto/phishing-url")
ds["train"].to_csv("data/raw/phishing_urls.csv", index=False)
```

---

## Run the Full Pipeline

Run these commands **in order** after activating your virtual environment:

```bash
# Step 1 — Preprocess all datasets (5-10 min)
python src/preprocess.py

# Step 2 — Build feature matrix (2-3 min)
python src/feature_engineering.py

# Step 3 — Train models (8-12 min)
python src/train_model.py

# Step 4 — Run adaptive experiment (15-20 min)
python experiments/adaptive_experiment.py

# Step 5 — Launch web application
streamlit run app/app.py
```

The app will open automatically at: **http://localhost:8501**

---

## System Architecture

```
Raw Message Input
       |
       v
[NLP Preprocessing]  <-- NLTK: lowercase, URL token, stopwords, lemmatize
       |
       v
[Feature Extraction]
   |-- TF-IDF        (10,000 features)
   |-- Psychological  (8 features x10 scaled)
   |-- Attack Pattern (4 features 0-3 scale)
   |
   |-- Total: 10,012 dimensions
       |
       +------------------+------------------+
       |                                     |
       v                                     v
[Layer 1: Random Forest]          [Layer 2: Rule Engine]
  97.65% - 98.18% accuracy          9 expert rule sets
  7-class prediction                CRITICAL/HIGH/MEDIUM/LOW
  Probability distribution          Evidence + explanation
       |                                     |
       +------------------+------------------+
                          |
                          v
                 [Decision Combiner]
                 ML score x 50% + Rule score x 50%
                 CRITICAL rules override ML prediction
                          |
                          v
                 [Threat Report Output]
                 Score: 0-100
                 Risk: LOW / MEDIUM / HIGH / CRITICAL
                 Category + Evidence + Safety Advice
```

---

## Feature Engineering Details

| Feature Group        | Dimensions | Description                              | Scaling  |
|----------------------|------------|------------------------------------------|----------|
| TF-IDF               | 10,000     | Unigrams + bigrams, sublinear_tf=True    | None     |
| Psychological (8)    | 8          | Credential(x5), Authority, Link,         | x10      |
|                      |            | Phrases(x4), Subtle(x2), Fear, Urgency,  |          |
|                      |            | Greed                                    |          |
| Attack Patterns (4)  | 4          | Obfuscated, Mixed signal,                | 0-3 scale|
|                      |            | Subtle manipulation, Context attack      |          |
| **TOTAL**            | **10,012** |                                          |          |

---

## Rule Engine — 9 Rules

| Rule | Name                  | Detects                            | Severity      | Score |
|------|-----------------------|------------------------------------|---------------|-------|
| 1    | Impersonation         | Authority impersonation            | CRITICAL      | 85    |
| 2    | Credential Theft      | OTP/password urgent request        | CRITICAL      | 90    |
| 3    | Urgency Escalation    | Time pressure + threat combo       | HIGH          | 70    |
| 4    | Context Attack        | Finance/legal/health/job hooks     | HIGH          | 65-70 |
| 5    | Subtle Manipulation   | Flattery, false intimacy, scarcity | MEDIUM-HIGH   | 20-60 |
| 6    | Obfuscation           | Leet speak, invisible chars, URLs  | HIGH-CRITICAL | 65-90 |
| 7    | Mixed Signal          | Trust words + attack words         | HIGH          | 70    |
| 8    | Malware Install       | Install app / delivery failed      | HIGH          | 72    |
| 9    | Safe Signals          | Genuine communication patterns     | LOW           | -30   |

---

## Adaptive Experiment — T1/T2a/T2b Protocol

```
Full Dataset (197,909 rows)
         |
    Stratified Split
    /     |      \
  70%    15%    15%
  T1     T2a    T2b
(train)(drift) (test)

Phase 1:  Train on T1  -->  Evaluate on T2b  ==>  BEFORE metrics
Phase 2:  Train on T1+T2a  -->  Evaluate on T2b  ==>  AFTER metrics
Phase 3:  Compare  -->  Prove improvement  ==>  ADAPTIVE VALIDATED
```

**Result:** All 4 metrics improved after retraining on T2a (new attack patterns),
proving the system adapts to evolving threats.

---

## Datasets for Class Balancing (Proposed Additional)

| Dataset                              | Link                                                              | Target Class       |
|--------------------------------------|-------------------------------------------------------------------|--------------------|
| difraud/difraud                      | huggingface.co/datasets/difraud/difraud                          | Phishing, Authority|
| discord-phishing-scam (2024-25)      | huggingface.co/datasets/wangyuancheng/discord-phishing-scam      | Credential Theft   |
| puyang2025/seven-phishing-emails     | huggingface.co/datasets/puyang2025/seven-phishing-email-datasets | Phishing, Authority|
| TExtPhish/TExtPhish                  | huggingface.co/datasets/TExtPhish/TExtPhish                      | Authority, Cred.   |
| Deysi/spam-detection-dataset         | huggingface.co/datasets/Deysi/spam-detection-dataset             | Urgency, Malware   |
| amitkedia/Financial-Fraud-Dataset    | huggingface.co/datasets/amitkedia/Financial-Fraud-Dataset        | Financial Scam     |
| zefang-liu/phishing-email-dataset    | huggingface.co/datasets/zefang-liu/phishing-email-dataset        | Phishing           |

---

## Technologies Used

| Technology    | Version | Purpose                          |
|---------------|---------|----------------------------------|
| Python        | 3.10+   | Core language                    |
| scikit-learn  | 1.8.0   | ML models, TF-IDF, metrics       |
| NLTK          | 3.9.4   | NLP preprocessing, lemmatization |
| pandas        | 2.3.3   | Data manipulation                |
| NumPy         | 1.26+   | Numerical operations             |
| SciPy         | 1.13+   | Sparse matrix (hstack)           |
| Streamlit     | 1.35+   | Web application                  |
| Matplotlib    | 3.10.8  | Confusion matrix plots           |
| joblib        | 1.4+    | Model serialization (.pkl)       |
| datasets      | 2.x     | Hugging Face dataset downloads   |

---

## Known Issues and Fixes

| Issue                            | Cause                                | Fix                                         |
|----------------------------------|--------------------------------------|---------------------------------------------|
| pip Fatal error on launch        | Old Python 3.13 path in pip          | Use python -m pip instead of pip            |
| venv activation blocked          | Windows execution policy             | Set-ExecutionPolicy RemoteSigned            |
| venv broken after moving folder  | Absolute paths in venv               | Delete venv and recreate on new drive       |
| App shows Safe for malware msg   | ML missed low-freq install pattern   | Rule 8 fires and overrides ML prediction    |
| credential_theft class = 0.2%    | Priority logic assigns to phishing   | Relaxed threshold + class weight cap 15.0   |
| LR takes 20+ minutes             | 7 classes x 138K samples too slow    | Remove LR, keep Random Forest only          |

---

## Author
Team-.APK
Team members- 1.Mohammad Kaif Raza
              2.Piyush Singh
              3.Adyan Raza
B.Tech — Computer Science & Engineering
Usha Martin University, Ranchi
Academic Year: 2025-2026

---

## License

This project is licensed under the MIT License.
Feel free to use, modify, and distribute with attribution.

---

## Acknowledgements

- Scikit-learn, NLTK, Streamlit, Pandas open-source communities
- Kaggle and Hugging Face for publicly available datasets
- Usha Martin University, Ranchi — Faculty of Computing and Information Technology# Adaptive-Detection-of-Evolving-Language-Based-Cyber-Attacks
# Adaptive-Detection-of-Evolving-Language-Based-Cyber-Attacks
# Adaptive-Detection-of-Evolving-Language-Based-Cyber-Attacks
