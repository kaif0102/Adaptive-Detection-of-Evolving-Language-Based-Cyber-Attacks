# =============================================================
# app.py — Two-Layer Cyber Attack Detection System
# Industry-Grade UI | Light Theme | Premium Design
# =============================================================

import os
import sys
import re
import joblib
import numpy as np
import streamlit as st
from scipy.sparse import hstack, csr_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, VECTORIZER_PATH
from src.rules_engine import run_rule_engine

st.set_page_config(
    page_title="CyberShield — Attack Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================
# PREMIUM CSS — Light Theme, Industry Grade
# =============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,300&family=DM+Mono:wght@400;500&family=Playfair+Display:wght@700;800&display=swap');

/* ── Root Variables ── */
:root {
    --navy:       #0f1f3d;
    --navy-mid:   #1a3060;
    --blue:       #1e4db7;
    --blue-light: #2563eb;
    --accent:     #e63946;
    --accent-soft:#fff0f1;
    --gold:       #f4a261;
    --green:      #2d6a4f;
    --green-soft: #d8f3dc;
    --orange:     #e07b39;
    --orange-soft:#fff3e8;
    --red:        #c1121f;
    --red-soft:   #ffe5e7;
    --yellow:     #b5830a;
    --yellow-soft:#fff8e1;
    --bg:         #f5f7fc;
    --bg-white:   #ffffff;
    --bg-subtle:  #eef2f9;
    --border:     #dde3f0;
    --border-dark:#b8c4dd;
    --text-main:  #0f1f3d;
    --text-sub:   #4a5578;
    --text-muted: #8892aa;
    --shadow-sm:  0 1px 4px rgba(15,31,61,0.07);
    --shadow-md:  0 4px 16px rgba(15,31,61,0.10);
    --shadow-lg:  0 12px 40px rgba(15,31,61,0.14);
    --radius:     12px;
    --radius-lg:  18px;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text-main) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    max-width: 1450px !important;
    margin: 0 auto !important;
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}
section[data-testid="stSidebar"] {
    background: var(--navy) !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] * {
    color: #c8d4f0 !important;
}
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #ffffff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    margin-top: 24px !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid rgba(255,255,255,0.12) !important;
}
section[data-testid="stSidebar"] .stSelectbox label {
    color: #a0b0d0 !important;
    font-size: 12px !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
}

/* ── Top Header Bar ── */
.cs-header {
    background: var(--navy);
    padding: 0 40px;
    height: 64px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 999;
    box-shadow: 0 2px 20px rgba(15,31,61,0.25);
}
.cs-header-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.cs-header-logo {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #2563eb, #1e4db7);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    box-shadow: 0 4px 12px rgba(37,99,235,0.4);
}
.cs-header-title {
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    font-size: 18px;
    color: #ffffff;
    letter-spacing: -0.02em;
}
.cs-header-sub {
    font-size: 11px;
    color: #6b84b8;
    font-weight: 400;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.cs-header-badges {
    display: flex;
    gap: 8px;
    align-items: center;
}
.cs-header-badge {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    color: #8ba4d4;
    font-size: 11px;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 500;
    letter-spacing: 0.03em;
}
.cs-header-badge.live {
    background: rgba(45,196,108,0.15);
    border-color: rgba(45,196,108,0.3);
    color: #4ade80;
}
.cs-header-badge.live::before {
    content: '●';
    margin-right: 5px;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

/* ── Main Content Wrapper ── */
.cs-main {
    width: 100%;
    max-width: 1400px;
    margin: 0 auto;
    padding: 12px 0 24px 0;
}

/* ── Page Section Title ── */
.cs-section-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--blue-light);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.cs-section-title {
    font-family: 'Playfair Display', serif;
    font-size: 28px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 4px;
    line-height: 1.2;
}
.cs-section-desc {
    font-size: 14px;
    color: var(--text-sub);
    margin-bottom: 24px;
    line-height: 1.6;
}
/* CENTER STREAMLIT CONTENT */
section.main > div {
    max-width: 100% !important;
    margin: 0 auto !important;
}

/* FIX COLUMN ALIGNMENT */
[data-testid="stHorizontalBlock"] {
    width: 100%;
    align-items: stretch;
}

/* PREVENT LEFT SHIFT */
.element-container {
    width: 100%;
}

/* ── Input Card ── */
.cs-input-card {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 28px;
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s, box-shadow 0.2s;
}
.cs-input-card:hover {
    border-color: var(--blue-light);
    box-shadow: 0 0 0 3px rgba(37,99,235,0.06), var(--shadow-md);
}
.cs-input-card label {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: var(--text-sub) !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    margin-bottom: 10px !important;
}
.stTextArea textarea {
    border: 1.5px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    color: var(--text-main) !important;
    background: var(--bg) !important;
    resize: none !important;
    line-height: 1.6 !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: var(--blue-light) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.10) !important;
    outline: none !important;
    background: #fff !important;
}
.stTextArea textarea::placeholder { color: var(--text-muted) !important; }

/* ── Primary Button ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1e4db7 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 14px 28px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.35) !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(37,99,235,0.40) !important;
    background: linear-gradient(135deg, #1a3fa0 0%, #1d55d6 100%) !important;
}
.stButton > button[kind="primary"]:active {
    transform: translateY(0) !important;
}

/* ── Secondary Button ── */
.stButton > button:not([kind="primary"]) {
    background: var(--bg-white) !important;
    color: var(--navy) !important;
    border: 1.5px solid var(--border-dark) !important;
    border-radius: 10px !important;
    padding: 12px 20px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: var(--blue-light) !important;
    background: var(--bg-subtle) !important;
}

/* ── How-it-works Card ── */
.cs-how-card {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 24px;
    height: 100%;
    box-shadow: var(--shadow-sm);
}
.cs-layer-badge {
    display: inline-block;
    background: var(--bg-subtle);
    color: var(--blue-light);
    font-size: 10px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
    border: 1px solid var(--border);
}
.cs-layer-badge.red { background: var(--red-soft); color: var(--red); border-color: #f5c6ca; }
.cs-layer-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 6px;
}
.cs-layer-desc {
    font-size: 13px;
    color: var(--text-sub);
    line-height: 1.6;
    margin-bottom: 14px;
}
.cs-layer-stat {
    display: flex;
    align-items: baseline;
    gap: 6px;
}
.cs-layer-stat-num {
    font-size: 26px;
    font-weight: 700;
    color: var(--navy);
    letter-spacing: -0.03em;
}
.cs-layer-stat-label {
    font-size: 12px;
    color: var(--text-muted);
    font-weight: 500;
}

/* ── Divider ── */
.cs-divider {
    border: none;
    border-top: 1.5px solid var(--border);
    margin: 28px 0;
}

/* ── Verdict Banner ── */
.cs-verdict {
    border-radius: var(--radius-lg);
    padding: 24px 28px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    border: 2px solid;
    position: relative;
    overflow: hidden;
}
.cs-verdict::before {
    content: '';
    position: absolute;
    top: 0; right: 0;
    width: 200px; height: 200px;
    border-radius: 50%;
    opacity: 0.07;
    transform: translate(50%, -50%);
}
.cs-verdict.safe {
    background: var(--green-soft);
    border-color: #74c69d;
}
.cs-verdict.safe::before { background: var(--green); }
.cs-verdict.danger {
    background: var(--red-soft);
    border-color: #f08080;
}
.cs-verdict.danger::before { background: var(--accent); }
.cs-verdict.warning {
    background: var(--orange-soft);
    border-color: #f4a261;
}
.cs-verdict.warning::before { background: var(--orange); }
.cs-verdict-icon {
    font-size: 42px;
    flex-shrink: 0;
    filter: drop-shadow(0 4px 8px rgba(0,0,0,0.12));
}
.cs-verdict-body { flex: 1; }
.cs-verdict-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 2px;
    opacity: 0.7;
}
.cs-verdict-title {
    font-family: 'Playfair Display', serif;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 4px;
    color: var(--navy);
}
.cs-verdict-desc { font-size: 14px; color: var(--text-sub); margin-bottom: 8px; }
.cs-verdict-advice {
    font-size: 13px;
    font-weight: 600;
    padding: 8px 14px;
    border-radius: 8px;
    display: inline-block;
    background: rgba(15,31,61,0.06);
    color: var(--navy);
}

/* ── Metric Cards ── */
.cs-metrics-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 24px;
}
.cs-metric {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    transition: transform 0.15s, box-shadow 0.15s;
}
.cs-metric:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}
.cs-metric-label {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-muted);
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.cs-metric-value {
    font-size: 22px;
    font-weight: 700;
    color: var(--navy);
    letter-spacing: -0.02em;
    line-height: 1;
    margin-bottom: 4px;
}
.cs-metric-sub {
    font-size: 11px;
    color: var(--text-muted);
    font-weight: 500;
}
.cs-metric.highlight { border-color: var(--blue-light); background: #f0f5ff; }
.cs-metric.highlight .cs-metric-value { color: var(--blue-light); }
.cs-metric.danger { border-color: #f08080; background: var(--red-soft); }
.cs-metric.danger .cs-metric-value { color: var(--red); }
.cs-metric.success { border-color: #74c69d; background: var(--green-soft); }
.cs-metric.success .cs-metric-value { color: var(--green); }
.cs-metric.warning { border-color: #f4a261; background: var(--orange-soft); }
.cs-metric.warning .cs-metric-value { color: var(--orange); }
.cs-metric.yellow { border-color: #f4d03f; background: var(--yellow-soft); }
.cs-metric.yellow .cs-metric-value { color: var(--yellow); }

/* ── Threat Bar ── */
.cs-threat-bar-wrap {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 22px;
    margin-bottom: 24px;
    box-shadow: var(--shadow-sm);
}
.cs-threat-bar-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}
.cs-threat-bar-title { font-size: 12px; font-weight: 600; color: var(--text-sub); text-transform: uppercase; letter-spacing: 0.07em; }
.cs-threat-bar-score { font-size: 20px; font-weight: 700; color: var(--navy); }
.cs-threat-bar-track {
    height: 10px;
    background: var(--bg-subtle);
    border-radius: 99px;
    overflow: hidden;
    position: relative;
}
.cs-threat-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
    position: relative;
}
.cs-threat-bar-fill::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.25) 100%);
    border-radius: 99px;
}
.cs-threat-bar-labels {
    display: flex;
    justify-content: space-between;
    margin-top: 6px;
}
.cs-threat-bar-label { font-size: 10px; color: var(--text-muted); font-weight: 500; }

/* ── Analysis Grid ── */
.cs-analysis-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 24px;
}
.cs-analysis-card {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
    box-shadow: var(--shadow-sm);
}
.cs-analysis-card-header {
    padding: 16px 22px;
    border-bottom: 1.5px solid var(--border);
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--bg-subtle);
}
.cs-analysis-card-icon {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px;
}
.cs-analysis-card-icon.blue { background: #dbeafe; }
.cs-analysis-card-icon.orange { background: var(--orange-soft); }
.cs-analysis-card-title {
    font-size: 14px;
    font-weight: 700;
    color: var(--navy);
}
.cs-analysis-card-sub { font-size: 11px; color: var(--text-muted); font-weight: 500; }
.cs-analysis-card-body { padding: 20px 22px; }

/* ── ML Prediction Box ── */
.cs-ml-prediction {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
    background: var(--bg-subtle);
    border-radius: 10px;
    margin-bottom: 16px;
    border: 1px solid var(--border);
}
.cs-ml-pred-emoji { font-size: 24px; }
.cs-ml-pred-label { font-size: 11px; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; }
.cs-ml-pred-value { font-size: 15px; font-weight: 700; color: var(--navy); }
.cs-ml-pred-conf { font-size: 12px; color: var(--text-sub); }

/* ── Probability Bars ── */
.cs-prob-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.cs-prob-label {
    font-size: 12px;
    color: var(--text-sub);
    font-weight: 500;
    width: 160px;
    flex-shrink: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cs-prob-track {
    flex: 1;
    height: 7px;
    background: var(--bg-subtle);
    border-radius: 99px;
    overflow: hidden;
}
.cs-prob-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #2563eb, #60a5fa);
    transition: width 0.6s ease;
}
.cs-prob-fill.top { background: linear-gradient(90deg, #1e4db7, #2563eb); }
.cs-prob-pct {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-sub);
    width: 38px;
    text-align: right;
    flex-shrink: 0;
    font-family: 'DM Mono', monospace;
}

/* ── Rule Engine ── */
.cs-rules-empty {
    text-align: center;
    padding: 32px 20px;
    color: var(--text-muted);
    font-size: 14px;
}
.cs-rules-empty-icon { font-size: 36px; margin-bottom: 8px; }
.cs-rules-count {
    font-size: 13px;
    color: var(--text-sub);
    margin-bottom: 14px;
    padding: 10px 14px;
    background: var(--bg-subtle);
    border-radius: 8px;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 500;
}

/* ── Rule Item ── */
.cs-rule-item {
    border: 1.5px solid var(--border);
    border-radius: 10px;
    margin-bottom: 10px;
    overflow: hidden;
    transition: box-shadow 0.15s;
}
.cs-rule-item:hover { box-shadow: var(--shadow-md); }
.cs-rule-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    cursor: pointer;
    user-select: none;
}
.cs-rule-severity {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.1em;
    padding: 3px 9px;
    border-radius: 99px;
    text-transform: uppercase;
    flex-shrink: 0;
}
.cs-rule-severity.CRITICAL { background: var(--red-soft); color: var(--red); border: 1px solid #f5c6ca; }
.cs-rule-severity.HIGH     { background: var(--orange-soft); color: var(--orange); border: 1px solid #f4c49e; }
.cs-rule-severity.MEDIUM   { background: var(--yellow-soft); color: var(--yellow); border: 1px solid #f4e18a; }
.cs-rule-severity.LOW      { background: var(--green-soft); color: var(--green); border: 1px solid #95d5b2; }
.cs-rule-name {
    flex: 1;
    font-size: 13px;
    font-weight: 600;
    color: var(--navy);
}
.cs-rule-score {
    font-size: 12px;
    font-weight: 700;
    font-family: 'DM Mono', monospace;
    color: var(--blue-light);
    background: #eff6ff;
    padding: 3px 9px;
    border-radius: 6px;
    flex-shrink: 0;
}
.cs-rule-body {
    padding: 14px 16px;
    background: var(--bg-subtle);
    border-top: 1px solid var(--border);
}
.cs-rule-field { margin-bottom: 8px; }
.cs-rule-field-label {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 2px;
}
.cs-rule-field-value {
    font-size: 13px;
    color: var(--text-sub);
    line-height: 1.5;
}
.cs-rule-field-value.evidence {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    background: #fff;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
}

/* ── Override Banner ── */
.cs-override-banner {
    background: var(--yellow-soft);
    border: 1.5px solid #f4d03f;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 20px;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}
.cs-override-icon { font-size: 20px; flex-shrink: 0; margin-top: 1px; }
.cs-override-title { font-size: 13px; font-weight: 700; color: var(--yellow); margin-bottom: 3px; }
.cs-override-body { font-size: 12px; color: var(--text-sub); line-height: 1.5; }

/* ── Cleaned Text ── */
.cs-cleaned-box {
    background: var(--bg-white);
    border: 1.5px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 22px;
    margin-bottom: 24px;
    box-shadow: var(--shadow-sm);
}
.cs-cleaned-label {
    font-size: 10px;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.cs-cleaned-text {
    font-family: 'DM Mono', monospace;
    font-size: 12.5px;
    color: var(--text-sub);
    background: var(--bg-subtle);
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    line-height: 1.7;
    word-break: break-word;
}

/* ── Sidebar Stats ── */
.cs-sidebar-stat {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.cs-sidebar-stat-label { font-size: 11px; color: #6b84b8; font-weight: 500; }
.cs-sidebar-stat-value { font-size: 14px; color: #ffffff; font-weight: 700; font-family: 'DM Mono', monospace; }

/* ── Category Pills (sidebar) ── */
.cs-cat-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border-radius: 8px;
    margin-bottom: 4px;
    font-size: 12px;
    color: #a0b4d4;
    font-weight: 500;
    transition: background 0.15s;
    cursor: default;
}
.cs-cat-pill:hover { background: rgba(255,255,255,0.06); }
.cs-cat-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── Spinner override ── */
.stSpinner > div { border-top-color: var(--blue-light) !important; }

/* ── Expander ── */
.streamlit-expanderHeader {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: var(--navy) !important;
    background: var(--bg-subtle) !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
}
.streamlit-expanderContent {
    border: 1px solid var(--border) !important;
    border-radius: 0 0 8px 8px !important;
    background: var(--bg-white) !important;
}

/* ── Selectbox ── */
.stSelectbox > div > div {
    border-radius: 8px !important;
    border-color: var(--border) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
}

/* ── Mobile responsive ── */
@media (max-width: 768px) {
    .cs-metrics-row { grid-template-columns: repeat(2, 1fr); }
    .cs-analysis-grid { grid-template-columns: 1fr; }
    .cs-main { padding: 20px 16px; }
}

/* ── Animations ── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
.cs-animate { animation: fadeInUp 0.4s ease forwards; }
.cs-animate-d1 { animation-delay: 0.05s; }
.cs-animate-d2 { animation-delay: 0.10s; }
.cs-animate-d3 { animation-delay: 0.15s; }
.cs-animate-d4 { animation-delay: 0.20s; }
</style>
""", unsafe_allow_html=True)

# =============================================================
# CATEGORY INFO
# =============================================================

CATEGORY_INFO = {
    'safe':                    {'id':0,'emoji':'✅','tone':'safe',   'desc':'This message appears safe and legitimate.','advice':'No action needed. Continue normally.'},
    'phishing':                {'id':1,'emoji':'🎣','tone':'danger', 'desc':'Attempts to steal credentials or personal information.','advice':'Do NOT click any links or provide personal information.'},
    'urgency_manipulation':    {'id':2,'emoji':'⚡','tone':'warning','desc':'Creates artificial urgency to force quick action.','advice':'Pause and verify. Legitimate services never demand instant action.'},
    'authority_impersonation': {'id':3,'emoji':'🎭','tone':'danger', 'desc':'Pretends to be from a trusted authority or institution.','advice':'Contact the real organization directly through official channels.'},
    'financial_scam':          {'id':4,'emoji':'💰','tone':'danger', 'desc':'Offers fake financial rewards or requests money transfer.','advice':'Never send money or share bank details based on an unsolicited message.'},
    'malware_suspicious_link': {'id':5,'emoji':'🦠','tone':'danger', 'desc':'Contains suspicious links or malware delivery attempts.','advice':'Do NOT click any links or download any attachments.'},
    'credential_theft':        {'id':6,'emoji':'🔑','tone':'danger', 'desc':'Specifically targets your passwords, OTPs, or account credentials.','advice':'Never share OTPs, passwords, or PINs with anyone ever.'},
}

RISK_META = {
    'LOW':      {'color':'#2d6a4f','bg':'#d8f3dc','border':'#74c69d','bar':'linear-gradient(90deg,#52b788,#74c69d)','label':'Low Risk'},
    'MEDIUM':   {'color':'#b5830a','bg':'#fff8e1','border':'#f4d03f','bar':'linear-gradient(90deg,#f4a261,#f4d03f)','label':'Medium Risk'},
    'HIGH':     {'color':'#e07b39','bg':'#fff3e8','border':'#f4a261','bar':'linear-gradient(90deg,#e07b39,#f4a261)','label':'High Risk'},
    'CRITICAL': {'color':'#c1121f','bg':'#ffe5e7','border':'#f08080','bar':'linear-gradient(90deg,#c1121f,#e63946)','label':'Critical Risk'},
}

CAT_COLORS = {
    'safe':'#52b788','phishing':'#e63946','urgency_manipulation':'#e07b39',
    'authority_impersonation':'#c1121f','financial_scam':'#9b2226',
    'malware_suspicious_link':'#6a0572','credential_theft':'#1e4db7',
}

# =============================================================
# KEYWORDS & PATTERNS
# =============================================================

URGENCY_WORDS    = ['urgent','immediately','now','hurry','fast','quickly','limited','expire','deadline','asap','instant','critical','emergency']
FEAR_WORDS       = ['blocked','suspended','terminated','closed','illegal','lawsuit','arrested','virus','hacked','compromised','stolen','fraud','unauthorized','suspicious','alert','warning','danger']
AUTHORITY_WORDS  = ['bank','rbi','sbi','hdfc','government','police','irs','fbi','ceo','manager','admin','administrator','official','support','helpdesk','microsoft','apple','paypal','amazon','netflix','google','security team','it department']
GREED_WORDS      = ['free','win','winner','prize','reward','bonus','lottery','million','cash','money','earn','investment','profit','guaranteed','offer','discount','congratulation','selected']
CREDENTIAL_WORDS = ['password','username','login','credential','verify','verification','confirm','otp','pin','ssn','credit card','account number','cvv','expiry']
LINK_WORDS       = ['click','link','http','www','download','attachment','open','visit','follow','tap','access','sign in','update','install']
PHISHING_PHRASES = ["upload your credentials","confirm your login details","verify your account","enter your password","provide your otp","update your account information"]
SUBTLE_PHRASES   = ["as discussed","to proceed","to continue","no rush but","when you can","for completion","as per request"]
OBFUSCATION_PATTERNS = [r'[0-9@$!]{2,}[a-z]{1,3}[0-9@$!]{2,}',r'\b[a-z]*[0-9]+[a-z]+[0-9]+[a-z]*\b',r'(?:[a-f0-9]{2}){4,}',r'[A-Za-z0-9+/]{20,}={0,2}',r'\u200b|\u200c|\u200d|\ufeff',r'(.)\1{4,}',r'\b(?:v3rify|s3cur|acc0unt|cl1ck|fr33)\b']
MIXED_PATTERNS   = [r'\b(trusted|verified|official|secure|legitimate)\b',r'\b(urgent|immediately|act now|expire|suspend)\b',r'\b(limited time|last chance|final notice)\b',r'\b(confirm|validate|update).{0,30}(account|info)\b',r'\b(bank|paypal|amazon|apple).{0,20}(verify|login|secure)\b']
SUBTLE_PATTERNS  = [r'\b(you have been selected|specially chosen|exclusive offer)\b',r'\b(as a valued|dear customer|dear friend|dear member)\b',r'\b(just for you|you deserve|congratulations)\b',r'\b(only a few left|running out|almost gone)\b',r'\b(as per our records|our system (detected|noticed))\b',r'\b(on behalf of|authorized by|in partnership with)\b',r'\b(no strings attached|completely free|risk.?free)\b']
CONTEXT_PATTERNS = [r'\b(wire transfer|bank (transfer|account)|routing number|swift code)\b',r'\b(irs|tax refund|tax return|stimulus|government (grant|payment))\b',r'\b(legal action|lawsuit|court order|warrant|law enforcement)\b',r'\b(covid|pandemic|vaccine|health (alert|warning|crisis))\b',r'\b(job offer|hiring|employment|hr department|payroll)\b',r'\b(natural disaster|flood|earthquake|relief (fund|payment))\b']

# =============================================================
# LOAD MODEL
# =============================================================

@st.cache_resource
def load_model():
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

# =============================================================
# FEATURE EXTRACTION
# =============================================================

def clean_text(text):
    from nltk.corpus import stopwords
    from nltk.stem   import WordNetLemmatizer
    lem = WordNetLemmatizer()
    sw  = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return ' '.join([lem.lemmatize(w) for w in text.split() if w not in sw and len(w) > 2])

def _count(text, patterns):
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))

def _ord(count):
    if count == 0: return 0
    elif count <= 2: return 1
    elif count <= 4: return 2
    return 3

def extract_psych(text):
    t = text.lower()
    ps = sum(2 for p in PHISHING_PHRASES if p in t)
    ss = sum(1 for p in SUBTLE_PHRASES   if p in t)
    return np.array([[
        sum(1 for w in CREDENTIAL_WORDS if w in t) * 5,
        sum(1 for w in AUTHORITY_WORDS  if w in t),
        sum(1 for w in LINK_WORDS       if w in t),
        ps * 4, ss * 2,
        sum(1 for w in FEAR_WORDS    if w in t),
        sum(1 for w in URGENCY_WORDS if w in t),
        sum(1 for w in GREED_WORDS   if w in t),
    ]])

def extract_attack(text):
    return np.array([[
        _ord(_count(text, OBFUSCATION_PATTERNS)),
        _ord(_count(text, MIXED_PATTERNS)),
        _ord(_count(text, SUBTLE_PATTERNS)),
        _ord(_count(text, CONTEXT_PATTERNS)),
    ]])

# =============================================================
# PREDICTION
# =============================================================

def predict(text, model, vectorizer):
    cleaned  = clean_text(text)
    tfidf    = vectorizer.transform([cleaned])
    psych    = extract_psych(text)
    attack   = extract_attack(text)
    combined = hstack([tfidf, csr_matrix(psych * 10), csr_matrix(attack)])

    ml_pred  = int(model.predict(combined)[0])
    ml_proba = model.predict_proba(combined)[0]
    ml_conf  = float(ml_proba[ml_pred])

    rule_result  = run_rule_engine(text, ml_pred, ml_conf)
    CATS         = list(CATEGORY_INFO.keys())
    final_cat    = rule_result.final_category
    if final_cat not in CATEGORY_INFO: final_cat = 'phishing'

    return {
        'final_category': final_cat,
        'ml_category':    CATS[ml_pred] if ml_pred < len(CATS) else 'phishing',
        'ml_confidence':  ml_conf,
        'ml_proba':       ml_proba,
        'rule_result':    rule_result,
        'cleaned_text':   cleaned,
        'rule_override':  rule_result.rule_override,
    }

# =============================================================
# HELPERS — render HTML components
# =============================================================

def render_metric(label, value, sub='', cls=''):
    return f"""
    <div class="cs-metric {cls}">
        <div class="cs-metric-label">{label}</div>
        <div class="cs-metric-value">{value}</div>
        {'<div class="cs-metric-sub">'+sub+'</div>' if sub else ''}
    </div>"""

def render_prob_bar(label, prob, top=False):
    pct  = round(prob * 100, 1)
    cls  = 'top' if top else ''
    return f"""
    <div class="cs-prob-row">
        <span class="cs-prob-label">{label}</span>
        <div class="cs-prob-track">
            <div class="cs-prob-fill {cls}" style="width:{pct}%"></div>
        </div>
        <span class="cs-prob-pct">{pct}%</span>
    </div>"""

def render_rule(rule):
    sev = rule.severity
    return f"""
    <div class="cs-rule-item">
        <div class="cs-rule-header">
            <span class="cs-rule-severity {sev}">{sev}</span>
            <span class="cs-rule-name">{rule.rule_name}</span>
            <span class="cs-rule-score">+{rule.score} pts</span>
        </div>
        <div class="cs-rule-body">
            <div class="cs-rule-field">
                <div class="cs-rule-field-label">Category Detected</div>
                <div class="cs-rule-field-value">{rule.category.replace('_',' ').title()}</div>
            </div>
            <div class="cs-rule-field">
                <div class="cs-rule-field-label">Evidence</div>
                <div class="cs-rule-field-value evidence">{rule.evidence}</div>
            </div>
            <div class="cs-rule-field">
                <div class="cs-rule-field-label">Explanation</div>
                <div class="cs-rule-field-value">{rule.explanation}</div>
            </div>
        </div>
    </div>"""

# =============================================================
# MAIN UI
# =============================================================

def main():
    # ── Header ──
    st.markdown("""
    <div class="cs-header">
        <div class="cs-header-brand">
            <div class="cs-header-logo">🛡️</div>
            <div>
                <div class="cs-header-title">CyberShield</div>
                <div class="cs-header-sub">Adaptive Attack Detector</div>
            </div>
        </div>
        <div class="cs-header-badges">
            <span class="cs-header-badge live">System Active</span>
            <span class="cs-header-badge">7 Categories</span>
            <span class="cs-header-badge">Two-Layer Detection</span>
            <span class="cs-header-badge">97.93% Accuracy</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Load Model ──
    try:
        model, vectorizer = load_model()
    except Exception as e:
        st.error(f"⚠️ Model files not found. Run `python src/train_model.py` first.\n\n`{e}`")
        return

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### 📊 Model Statistics")
        stats = [("Accuracy","97.93%"),("F1 Score","0.9792"),("Training Rows","197,909"),("Features","10,012"),("Categories","7")]
        for label, val in stats:
            st.markdown(f"""
            <div class="cs-sidebar-stat">
                <span class="cs-sidebar-stat-label">{label}</span>
                <span class="cs-sidebar-stat-value">{val}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("### 🎯 Attack Categories")
        cat_dots = {'safe':'#52b788','phishing':'#e63946','urgency_manipulation':'#e07b39',
                    'authority_impersonation':'#c1121f','financial_scam':'#9b2226',
                    'malware_suspicious_link':'#6a0572','credential_theft':'#1e4db7'}
        for cat, info in CATEGORY_INFO.items():
            color = cat_dots[cat]
            name  = cat.replace('_',' ').title()
            st.markdown(f"""
            <div class="cs-cat-pill">
                <div class="cs-cat-dot" style="background:{color};"></div>
                {info['emoji']} {name}
            </div>""", unsafe_allow_html=True)

        st.markdown("### 📝 Quick Examples")
        examples = {
            "-- Select an example --":                "",
            "Authority Impersonation — HDFC Bank":   "As a valued customer of HDFC Bank, we noticed unusual activity on your account. Please verify your account details immediately to avoid suspension.",
            "Legal Threat — Income Tax":             "This is a notice from the Income Tax Department. A warrant has been issued for your arrest due to tax evasion. Call immediately to resolve.",
            "Obfuscation — Leet Speak Attack":       "V3r1fy your acc0unt n0w or it w1ll be cl0sed: http://secure-bank.tk/l0gin",
            "Credential Theft — OTP Request":        "Your OTP is required to complete verification. Please share your OTP and password immediately to avoid account closure.",
            "Financial Scam — Lottery":              "Congratulations! You won a lottery of $1,000,000. Send your bank account details and routing number to claim your prize.",
            "Subtle Manipulation — BEC Style":       "As per our records, you have been selected exclusively. Kindly confirm your details to proceed with your reward.",
            "Safe — Casual Message":                 "Hey, are we still on for lunch tomorrow at 1pm? Let me know!",
        }
        selected = st.selectbox("Load example:", list(examples.keys()), label_visibility="collapsed")

    # ── Main Content ──
    # st.markdown('<div class="cs-main">', unsafe_allow_html=True)
    st.markdown('<div class="cs-main-wrapper"><div class="cs-main">', unsafe_allow_html=True)
    # ── Input Section ──
    st.markdown("""
    <div class="cs-section-label">Message Analysis</div>
    <div class="cs-section-title">Analyze Any Message</div>
    <div class="cs-section-desc">
        Paste any email, SMS, or chat message below. The two-layer system will classify it
        into one of 7 attack categories and produce an evidence-based threat assessment.
    </div>
    """, unsafe_allow_html=True)

    col_input, col_info = st.columns([3, 1], gap="large")

    with col_input:
        default_val = examples.get(selected, "") if selected != "-- Select an example --" else ""
        user_input  = st.text_area(
            "Message Input",
            value=default_val,
            height=180,
            placeholder="Paste any email body, SMS, or chat message here…",
            label_visibility="collapsed",
        )
        btn_col, clear_col = st.columns([4, 1], gap="small")
        with btn_col:
            analyze = st.button("🔍  Analyze Message", type="primary", use_container_width=True)
        with clear_col:
            clear = st.button("✕  Clear", use_container_width=True)
        if clear:
            user_input = ""

    with col_info:
        st.markdown("""
        <div class="cs-how-card">
            <div class="cs-layer-badge">Layer 1</div>
            <div class="cs-layer-title">ML Classification</div>
            <div class="cs-layer-desc">Random Forest trained on 197,909 real-world messages across 7 attack categories.</div>
            <div class="cs-layer-stat">
                <span class="cs-layer-stat-num">96.6%</span>
                <span class="cs-layer-stat-label">accuracy</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="cs-how-card">
            <div class="cs-layer-badge red">Layer 2</div>
            <div class="cs-layer-title">Rule Engine</div>
            <div class="cs-layer-desc">9 expert rules detect obfuscation, context attacks, and credential theft the ML model may miss.</div>
            <div class="cs-layer-stat">
                <span class="cs-layer-stat-num">9</span>
                <span class="cs-layer-stat-label">expert rules</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Results ──
    if analyze and user_input and user_input.strip():
        with st.spinner("Running two-layer analysis…"):
            result = predict(user_input, model, vectorizer)

        final_cat   = result['final_category']
        rule_result = result['rule_result']
        info        = CATEGORY_INFO[final_cat]
        risk_meta   = RISK_META[rule_result.risk_level]
        score       = rule_result.threat_score

        st.markdown('<hr class="cs-divider">', unsafe_allow_html=True)
        st.markdown('<div class="cs-section-label">Detection Result</div>', unsafe_allow_html=True)

        # ── Verdict Banner ──
        tone  = info['tone']
        emoji = info['emoji']
        title = final_cat.replace('_', ' ').title()
        st.markdown(f"""
        <div class="cs-verdict {tone} cs-animate">
            <div class="cs-verdict-icon">{emoji}</div>
            <div class="cs-verdict-body">
                <div class="cs-verdict-label">{'Attack Detected' if tone != 'safe' else 'No Threat Detected'}</div>
                <div class="cs-verdict-title">{title}</div>
                <div class="cs-verdict-desc">{info['desc']}</div>
                <span class="cs-verdict-advice">{'🚨 ' if tone != 'safe' else '✅ '}{info['advice']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Override Banner ──
        if result['rule_override']:
            ml_cat_display = result['ml_category'].replace('_', ' ').title()
            st.markdown(f"""
            <div class="cs-override-banner cs-animate cs-animate-d1">
                <div class="cs-override-icon">⚠️</div>
                <div>
                    <div class="cs-override-title">Rule Override Active</div>
                    <div class="cs-override-body">
                        The ML model predicted <strong>{ml_cat_display}</strong>.
                        A CRITICAL-severity rule overrode this to <strong>{title}</strong>.<br>
                        Reason: {rule_result.summary}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Metric Cards ──
        risk_level = rule_result.risk_level
        risk_cls   = {'LOW':'success','MEDIUM':'yellow','HIGH':'warning','CRITICAL':'danger'}.get(risk_level,'')
        conf_pct   = f"{result['ml_confidence']*100:.1f}%"
        override   = "Yes ⚠️" if result['rule_override'] else "No ✅"
        n_rules    = len(rule_result.triggered_rules)

        st.markdown(f"""
        <div class="cs-metrics-row cs-animate cs-animate-d2">
            {render_metric("Final Category", title, f"{emoji} Detected Type", "highlight")}
            {render_metric("Threat Score", f"{score}/100", "Combined Score", risk_cls)}
            {render_metric("Risk Level", risk_level, risk_meta['label'], risk_cls)}
            {render_metric("ML Confidence", conf_pct, "Layer 1 Certainty", "")}
            {render_metric("Rules Fired", str(n_rules), "Layer 2 Matches", "danger" if n_rules > 0 else "success")}
        </div>
        """, unsafe_allow_html=True)

        # ── Threat Bar ──
        bar_color = risk_meta['bar']
        st.markdown(f"""
        <div class="cs-threat-bar-wrap cs-animate cs-animate-d3">
            <div class="cs-threat-bar-top">
                <span class="cs-threat-bar-title">Combined Threat Score</span>
                <span class="cs-threat-bar-score" style="color:{risk_meta['color']}">{score} / 100 — {risk_level}</span>
            </div>
            <div class="cs-threat-bar-track">
                <div class="cs-threat-bar-fill" style="width:{score}%;background:{bar_color}"></div>
            </div>
            <div class="cs-threat-bar-labels">
                <span class="cs-threat-bar-label">0 — Safe</span>
                <span class="cs-threat-bar-label">30 — Medium</span>
                <span class="cs-threat-bar-label">50 — High</span>
                <span class="cs-threat-bar-label">70 — Critical</span>
                <span class="cs-threat-bar-label">100</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Layer-by-Layer Analysis ──
        st.markdown('<div class="cs-analysis-grid cs-animate cs-animate-d4">', unsafe_allow_html=True)

        col_ml, col_rules = st.columns(2, gap="medium")

        with col_ml:
            ml_cat   = result['ml_category']
            ml_info  = CATEGORY_INFO.get(ml_cat, CATEGORY_INFO['phishing'])
            ml_emoji = ml_info['emoji']
            ml_title = ml_cat.replace('_', ' ').title()
            ml_conf  = f"{result['ml_confidence']*100:.1f}%"
            cats     = list(CATEGORY_INFO.keys())
            proba    = result['ml_proba']

            st.markdown(f"""
            <div class="cs-analysis-card">
                <div class="cs-analysis-card-header">
                    <div class="cs-analysis-card-icon blue">🤖</div>
                    <div>
                        <div class="cs-analysis-card-title">Layer 1 — ML Model</div>
                        <div class="cs-analysis-card-sub">Random Forest Classification</div>
                    </div>
                </div>
                <div class="cs-analysis-card-body">
                    <div class="cs-ml-prediction">
                        <span class="cs-ml-pred-emoji">{ml_emoji}</span>
                        <div>
                            <div class="cs-ml-pred-label">ML Prediction</div>
                            <div class="cs-ml-pred-value">{ml_title}</div>
                            <div class="cs-ml-pred-conf">Confidence: {ml_conf}</div>
                        </div>
                    </div>
                    <div style="margin-bottom:12px">
                        <div class="cs-rule-field-label" style="margin-bottom:10px">Probability Breakdown</div>
                        {''.join([
                            render_prob_bar(
                                c.replace("_", " ").title(),
                                float(p),
                                c == ml_cat
                            )
                            for c, p in zip(cats, proba[:len(cats)])
                        ])}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_rules:
            if rule_result.triggered_rules:
                rules_html = ''.join([render_rule(r) for r in rule_result.triggered_rules])
                count_html = f"""<div class="cs-rules-count">
                    ⚡ <strong>{len(rule_result.triggered_rules)} rule(s) triggered</strong>
                    — Combined rule score: {min(sum(r.score for r in rule_result.triggered_rules), 100)} pts
                </div>"""
            else:
                rules_html = '<div class="cs-rules-empty"><div class="cs-rules-empty-icon">✅</div>No rules triggered — message appears safe</div>'
                count_html = ''

            st.markdown(f"""
            <div class="cs-analysis-card">
                <div class="cs-analysis-card-header">
                    <div class="cs-analysis-card-icon orange">⚖️</div>
                    <div>
                        <div class="cs-analysis-card-title">Layer 2 — Rule Engine</div>
                        <div class="cs-analysis-card-sub">Expert Pattern Detection</div>
                    </div>
                </div>
                <div class="cs-analysis-card-body">
                    {count_html}
                    {rules_html}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)

        # ── Cleaned Text ──
        cleaned = result['cleaned_text']
        st.markdown(f"""
        <div class="cs-cleaned-box">
            <div class="cs-cleaned-label">🔬 NLP Preprocessed Text <span style="color:#b0bbd4;font-weight:400;text-transform:none;font-size:11px;letter-spacing:0">— after lowercase, stopword removal, and lemmatization</span></div>
            <div class="cs-cleaned-text">{cleaned if cleaned else '<em style="color:#aaa">Empty after preprocessing</em>'}</div>
        </div>
        """, unsafe_allow_html=True)

    elif analyze and (not user_input or not user_input.strip()):
        st.markdown("""
        <div style="background:#fff8e1;border:1.5px solid #f4d03f;border-radius:10px;padding:16px 20px;color:#b5830a;font-size:14px;font-weight:500;margin-top:20px;">
            ⚠️ Please paste a message into the input area before clicking Analyze.
        </div>
        """, unsafe_allow_html=True)

    # ── Footer ──
    st.markdown("""
    <div style="text-align:center;padding:40px 0 20px;color:#aab;font-size:12px;border-top:1.5px solid #dde3f0;margin-top:40px;">
        <strong style="color:#1e4db7">CyberShield</strong> — Adaptive Detection of Evolving Language-Based Cyber Attacks
        &nbsp;·&nbsp; Two-Layer System: ML + Rule Engine
        &nbsp;·&nbsp; B.Tech Project · Usha Martin University
    </div>
    """, unsafe_allow_html=True)

    # st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
