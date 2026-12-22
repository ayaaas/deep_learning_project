import streamlit as st
import pandas as pd
import csv
import io
import base64
import html
from datetime import datetime
from pathlib import Path

from PIL import Image

from ui.api_client import (
    api_ok,
    send_document,
    list_documents,
    update_document,
    export_csv,
    image_bytes,
    ApiError
)


# ============================================================
# PARTIE 1 : CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"


def load_asset_b64(filename):
    """Retourne l'image (dossier assets/) encodée en base64, ou None si absente."""

    path = ASSETS_DIR / filename

    if not path.exists():
        return None

    return base64.b64encode(path.read_bytes()).decode("utf-8")


def load_favicon():
    """Icône d'onglet du navigateur (emoji si le fichier est absent)."""

    path = ASSETS_DIR / "favicon.png"

    if path.exists():
        return Image.open(path)

    return "📄"


st.set_page_config(
    page_title="DocuMind AI",
    page_icon=load_favicon(),
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PARTIE 2 : THEME  (bleu nuit #1A2B3C + vert émeraude #0E8A6A)
# ============================================================
#
#   NAVY        #1A2B3C   texte, titres, sidebar
#   NAVY DARK   #121F2D   dégradé sidebar
#   GREEN       #0E8A6A   boutons, accents, éléments actifs
#   GREEN DARK  #0A6F55   survol
#   GREEN LIGHT #34D3A1   lueurs sur fond sombre
#   GREEN TINT  #E3F4EE   fonds légers
#   BACKGROUND  #F2F7F7   fond de page
#   BORDER      #DCE7E7   bordures
#

st.markdown("""
<style>

:root {
    --navy: #1A2B3C;
    --navy-dark: #121F2D;
    --green: #0E8A6A;
    --green-dark: #0A6F55;
    --green-light: #34D3A1;
    --green-tint: #E3F4EE;
    --bg: #F2F7F7;
    --border: #DCE7E7;
    --muted: #64788A;
}

/* Fond de l'application */
.stApp {
    background-color: var(--bg);
}
/* Cache la barre du haut (Stop, Deploy, menu) */
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}

footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Titres */
h1, h2, h3, h4, h5 {
    color: var(--navy);
}

h1 {
    font-weight: 800;
    letter-spacing: -0.5px;
}

/* ===================================================== */
/* SIDEBAR                                               */
/* ===================================================== */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy-dark) 0%, var(--navy) 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.5rem;
}

section[data-testid="stSidebar"] * {
    color: #CBD5E1;
}

/* Logo (image) */
section[data-testid="stSidebar"] .sb-brand-logo {
    padding: 10px 6px 20px 6px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 18px;
    text-align: center;
}

section[data-testid="stSidebar"] .sb-brand-logo img {
    width: 78%;
    max-width: 190px;
    height: auto;
}

/* Marque (version texte, si le logo est absent) */
section[data-testid="stSidebar"] .sb-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 4px 18px 4px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 18px;
}

section[data-testid="stSidebar"] .sb-logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--green) 0%, var(--green-light) 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
    box-shadow: 0 6px 16px rgba(14, 138, 106, 0.45);
    flex-shrink: 0;
}

section[data-testid="stSidebar"] .sb-brand-name {
    color: #FFFFFF;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.2px;
    line-height: 1.2;
}

section[data-testid="stSidebar"] .sb-brand-tag {
    color: #7F9AAE;
    font-size: 0.72rem;
    letter-spacing: 0.4px;
    text-transform: uppercase;
    margin-top: 2px;
}

/* Titres de section */
section[data-testid="stSidebar"] .sb-section {
    color: #6B8296;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    padding: 0 6px;
    margin: 4px 0 8px 0;
}

/* Navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 4px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100%;
    margin: 0;
    padding: 11px 14px;
    border-radius: 10px;
    border: 1px solid transparent;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #CBD5E1 !important;
    font-size: 0.95rem;
    font-weight: 500;
    margin: 0;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: rgba(14, 138, 106, 0.25);
    border-color: rgba(52, 211, 161, 0.45);
    box-shadow: inset 3px 0 0 var(--green-light);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700;
}

/* Carte de statut */
section[data-testid="stSidebar"] .sb-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 12px 14px;
}

section[data-testid="stSidebar"] .sb-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 0;
    font-size: 0.82rem;
}

section[data-testid="stSidebar"] .sb-row + .sb-row {
    border-top: 1px solid rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] .sb-key {
    color: #8BA2B5;
}

section[data-testid="stSidebar"] .sb-val {
    color: #F1F5F9;
    font-weight: 600;
}

section[data-testid="stSidebar"] .sb-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
}

section[data-testid="stSidebar"] .sb-pill.online {
    background: rgba(52, 211, 161, 0.15);
    color: var(--green-light);
}

section[data-testid="stSidebar"] .sb-pill.offline {
    background: rgba(239, 68, 68, 0.15);
    color: #F87171;
}

section[data-testid="stSidebar"] .sb-pill-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
}

section[data-testid="stSidebar"] .sb-pill.online .sb-pill-dot {
    animation: sbPulse 1.8s ease-in-out infinite;
}

@keyframes sbPulse {
    0%   { box-shadow: 0 0 0 0 rgba(52, 211, 161, 0.6); }
    70%  { box-shadow: 0 0 0 6px rgba(52, 211, 161, 0); }
    100% { box-shadow: 0 0 0 0 rgba(52, 211, 161, 0); }
}

section[data-testid="stSidebar"] .sb-footer {
    margin-top: 22px;
    padding-top: 14px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    text-align: center;
    color: #6B8296;
    font-size: 0.72rem;
    line-height: 1.6;
}

/* ===================================================== */
/* COMPOSANTS                                            */
/* ===================================================== */

/* Boutons principaux */
.stButton > button {
    background-color: var(--green);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    transition: all 0.15s ease;
}

.stButton > button:hover {
    background-color: var(--green-dark);
    color: white;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(14, 138, 106, 0.3);
}

.stButton > button:focus:not(:active) {
    color: white;
    border: none;
    box-shadow: 0 0 0 3px rgba(14, 138, 106, 0.25);
}

/* Boutons de téléchargement : bleu nuit */
.stDownloadButton > button {
    background-color: var(--navy);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.15s ease;
}

.stDownloadButton > button:hover {
    background-color: var(--navy-dark);
    color: white;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(26, 43, 60, 0.3);
}

/* Métriques */
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid var(--border);
    border-left: 4px solid var(--green);
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stMetricValue"] {
    color: var(--navy);
}

/* Cartes */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border-radius: 12px;
}

/* Champs de saisie */
.stTextInput input,
.stTextArea textarea {
    border-radius: 8px;
    border-color: var(--border);
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--green);
    box-shadow: 0 0 0 2px rgba(14, 138, 106, 0.2);
}

/* Zone d'upload */
[data-testid="stFileUploaderDropzone"] {
    background-color: white;
    border: 2px dashed #9CCFBF;
    border-radius: 12px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--green);
    background-color: var(--green-tint);
}

/* Expander */
[data-testid="stExpander"] {
    background-color: white;
    border: 1px solid var(--border);
    border-radius: 12px;
}

/* Tableaux */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* Séparateurs et légendes */
hr {
    border-color: var(--border);
}

.stCaption {
    color: var(--muted);
}

/* Liens */
a {
    color: var(--green);
}

/* ===================================================== */
/* DASHBOARD                                             */
/* ===================================================== */

.dash-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, var(--navy-dark) 0%, var(--navy) 60%, #14543F 150%);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 10px 28px rgba(18, 31, 45, 0.18);
}

.dash-hero::after {
    content: "";
    position: absolute;
    right: -50px;
    top: -70px;
    width: 260px;
    height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(52, 211, 161, 0.35), rgba(52, 211, 161, 0) 70%);
}

.dash-eyebrow {
    color: #7FD9BC;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.dash-title {
    color: #FFFFFF;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 4px 0 2px 0;
}

.dash-sub {
    color: #B7C6D2;
    font-size: 0.95rem;
}

.kpi-card {
    display: flex;
    align-items: center;
    gap: 14px;
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}

.kpi-card:hover {
    box-shadow: 0 8px 22px rgba(26, 43, 60, 0.08);
    transform: translateY(-2px);
}

.kpi-icon {
    width: 48px;
    height: 48px;
    border-radius: 12px;
    background: var(--green-tint);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    flex-shrink: 0;
}

.kpi-label {
    color: var(--muted);
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

.kpi-value {
    color: var(--navy);
    font-size: 1.7rem;
    font-weight: 800;
    line-height: 1.2;
}

.kpi-value.ok   { color: var(--green); }
.kpi-value.down { color: #DC2626; }

.kpi-caption {
    color: var(--muted);
    font-size: 0.76rem;
}

.step {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    padding: 11px 0;
    border-bottom: 1px solid var(--border);
}

.step:last-of-type {
    border-bottom: none;
}

.step-num {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--green);
    color: white;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.step-title {
    color: var(--navy);
    font-weight: 700;
    font-size: 0.95rem;
}

.step-text {
    color: var(--muted);
    font-size: 0.84rem;
    line-height: 1.4;
}

.tip-card {
    background: var(--green-tint);
    border: 1px solid #BFE5D8;
    border-radius: 10px;
    padding: 11px 14px;
    color: var(--green-dark);
    font-size: 0.84rem;
    margin-top: 10px;
}

.empty-state {
    text-align: center;
    padding: 34px 10px;
    color: var(--muted);
}

.empty-icon {
    font-size: 2.4rem;
    margin-bottom: 6px;
}

.empty-title {
    color: var(--navy);
    font-weight: 700;
    font-size: 1.05rem;
    margin-bottom: 4px;
}

/* ===================================================== */
/* NEW SCAN : WORKFLOW                                   */
/* ===================================================== */

/* ---- Fil d'étapes (Upload > Analysis > Results) ---- */
.wf-stepper {
    display: flex;
    align-items: center;
    justify-content: center;
    max-width: 520px;
    margin: 0 auto 26px auto;
}

.wf-step {
    display: flex;
    align-items: center;
    gap: 8px;
}

.wf-dot {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: #E2EBEB;
    color: #7B8D9B;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

.wf-label {
    color: #7B8D9B;
    font-weight: 600;
    font-size: 0.88rem;
}

.wf-step.active .wf-dot {
    background: var(--green);
    color: #FFFFFF;
    box-shadow: 0 0 0 4px rgba(14, 138, 106, 0.18);
}

.wf-step.active .wf-label {
    color: var(--navy);
}

.wf-step.done .wf-dot {
    background: var(--green);
    color: #FFFFFF;
}

.wf-step.done .wf-label {
    color: var(--green-dark);
}

.wf-line {
    flex: 1;
    height: 2px;
    min-width: 40px;
    margin: 0 12px;
    background: #E2EBEB;
}

.wf-line.done {
    background: var(--green);
}

/* ---- Écran 1 : Upload ---- */
.up-hero {
    text-align: center;
    margin-bottom: 18px;
}

.up-icon {
    width: 64px;
    height: 64px;
    border-radius: 18px;
    background: var(--green-tint);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    margin-bottom: 10px;
}

.up-title {
    color: var(--navy);
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.4px;
}

.up-sub {
    color: var(--muted);
    font-size: 0.95rem;
    margin-top: 4px;
}

[data-testid="stFileUploaderDropzone"] {
    padding: 44px 20px;
    border-radius: 16px;
}

[data-testid="stFileUploaderDropzone"] button {
    background: var(--green);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--green-dark);
    color: #FFFFFF;
}

/* ---- Écran 2 : Analyse ---- */
.proc-stage {
    text-align: center;
    line-height: 1.4;
}

.proc-thumb {
    position: relative;
    display: inline-block;
    max-width: 100%;
    overflow: hidden;
    border-radius: 12px;
    border: 1px solid var(--green-light);
    box-shadow: 0 0 24px rgba(52, 211, 161, 0.35);
    background: var(--navy-dark);
    line-height: 0;
}

.proc-thumb img {
    display: block;
    width: auto;
    height: auto;
    max-width: 100%;
    max-height: 38vh;
    filter: brightness(0.9);
}

/* Faisceau lumineux : descend puis remonte en continu */
.scan-beam {
    position: absolute;
    left: 0;
    right: 0;
    height: 100px;
    top: -50px;
    background: linear-gradient(
        to bottom,
        rgba(52, 211, 161, 0) 0%,
        rgba(52, 211, 161, 0.25) 50%,
        rgba(52, 211, 161, 0) 100%
    );
    animation: scanMove 2.6s ease-in-out infinite alternate;
    pointer-events: none;
}

.scan-beam::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 50%;
    height: 3px;
    transform: translateY(-50%);
    background: var(--green-light);
    box-shadow:
        0 0 8px 2px rgba(52, 211, 161, 0.9),
        0 0 24px 8px rgba(52, 211, 161, 0.5),
        0 0 48px 16px rgba(14, 138, 106, 0.35);
}

@keyframes scanMove {
    from { top: -50px; }
    to   { top: calc(100% - 50px); }
}

.proc-title {
    color: var(--navy);
    font-size: 1.6rem;
    font-weight: 800;
    letter-spacing: -0.4px;
    margin-top: 20px;
}

.proc-sub {
    color: var(--muted);
    font-size: 0.93rem;
    margin-top: 4px;
}

.proc-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    margin-top: 20px;
    box-shadow: 0 6px 20px rgba(26, 43, 60, 0.06);
}

.proc-file {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
}

.proc-file-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: var(--green-tint);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
}

.proc-file-name {
    color: var(--navy);
    font-weight: 700;
    word-break: break-all;
    line-height: 1.25;
}

.proc-file-meta {
    color: var(--muted);
    font-size: 0.78rem;
}

.proc-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: var(--muted);
    margin-bottom: 6px;
}

.proc-labels .live {
    color: var(--green);
    font-weight: 600;
    animation: blink 1.4s ease-in-out infinite;
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.45; }
}

/* Barre de progression : avance vite puis ralentit */
.pbar {
    height: 6px;
    background: var(--green-tint);
    border-radius: 999px;
    overflow: hidden;
}

.pbar-fill {
    height: 100%;
    width: 0;
    background: linear-gradient(90deg, var(--green), var(--green-light));
    border-radius: 999px;
    animation: pfill 30s cubic-bezier(0.15, 0.6, 0.3, 1) forwards;
}

@keyframes pfill {
    to { width: 94%; }
}

/* Étapes : chaque étape s'active puis se coche, la dernière reste active */
.psteps {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 18px;
}

.pstep {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 9px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #FAFCFC;
    opacity: 0.55;
    animation:
        pstepIn 0.4s ease var(--d) forwards,
        pstepDone 0.4s ease var(--d2) forwards;
}

.pstep:nth-child(1) { --d: 0s;  --d2: 3s; }
.pstep:nth-child(2) { --d: 3s;  --d2: 6s; }
.pstep:nth-child(3) { --d: 6s;  --d2: 9s; }
.pstep:nth-child(4) { --d: 9s;  --d2: 12s; }
.pstep:nth-child(5) { --d: 12s; --d2: 9999s; }

@keyframes pstepIn {
    to { opacity: 1; background: var(--green-tint); border-color: #9CCFBF; }
}

@keyframes pstepDone {
    to { opacity: 1; background: #FFFFFF; border-color: var(--border); }
}

.pstep-icon {
    position: relative;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: #E2EBEB;
    color: #7B8D9B;
    font-size: 0.8rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    animation:
        iconIn 0.4s ease var(--d) forwards,
        iconDone 0.4s ease var(--d2) forwards;
}

@keyframes iconIn {
    to { background: var(--green); color: #FFFFFF; box-shadow: 0 0 0 4px rgba(14, 138, 106, 0.2); }
}

@keyframes iconDone {
    to { background: var(--green); color: #FFFFFF; box-shadow: none; }
}

.pstep-icon .n {
    animation: fadeOut 0.2s ease var(--d2) forwards;
}

.pstep-icon .c {
    position: absolute;
    opacity: 0;
    animation: fadeIn 0.2s ease var(--d2) forwards;
}

@keyframes fadeOut { to { opacity: 0; } }
@keyframes fadeIn  { to { opacity: 1; } }

.pstep-title {
    color: var(--navy);
    font-weight: 600;
    font-size: 0.9rem;
    text-align: left;
}

.pstep-desc {
    color: var(--muted);
    font-size: 0.78rem;
    text-align: left;
}

/* ---- Écran 3 : Résultats ---- */
.res-title {
    color: var(--navy);
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    line-height: 1.2;
}

.res-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-top: 6px;
}

.res-file {
    color: var(--muted);
    font-size: 0.9rem;
    word-break: break-all;
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 999px;
    background: #EDF2F2;
    color: var(--navy);
    font-size: 0.76rem;
    font-weight: 600;
}

.badge.ok {
    background: var(--green-tint);
    color: var(--green-dark);
}

.pipe-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 14px 0 18px 0;
}

.pipe-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: white;
    border: 1px solid var(--border);
    color: var(--navy);
    font-size: 0.8rem;
    font-weight: 600;
}

.pipe-chip .ck {
    color: var(--green);
}

.card-label {
    color: var(--muted);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.sstep-head {
    display: flex;
    gap: 12px;
    align-items: center;
    margin-bottom: 10px;
}

.sstep-num {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--green);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    flex-shrink: 0;
}

.sstep-title {
    color: var(--navy);
    font-weight: 700;
    font-size: 1rem;
}

.sstep-desc {
    color: var(--muted);
    font-size: 0.82rem;
}

/* Images : jamais plus hautes que l'écran */
[data-testid="stImage"] img {
    max-height: 62vh;
    object-fit: contain;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# PARTIE 3 : FONCTIONS UTILITAIRES
# ============================================================

def get_documents():

    try:
        response = list_documents()

        if isinstance(response, list):
            return response

        if isinstance(response, dict):
            return response.get("documents", [])

        return []

    except ApiError as e:
        st.error(f"Unable to retrieve documents: {e}")
        return []


def get_field_details(result):
    """Champs bruts de l'extraction : {nom: {"value", "confidence", "source", ...}}."""

    extraction = result.get("extraction", {})

    if not isinstance(extraction, dict):
        return {}

    fields = extraction.get("fields", {})

    if isinstance(fields, dict):
        return fields

    return {}


def get_document_fields(result):
    """Valeur seule de chaque champ (l'extraction renvoie aussi confiance et source)."""

    details = get_field_details(result)

    fields = {
        key: field.get("value") if isinstance(field, dict) else field
        for key, field in details.items()
    }

    total = details.get("total")

    if isinstance(total, dict) and "currency" in total:
        fields["currency"] = total.get("currency")   # la devise est rangée avec le total

    return fields


def changed_fields(original, edited):
    """Champs modifiés par l'utilisateur, au format attendu par PUT /documents/{id}."""

    changes = {}

    for key, value in edited.items():

        text = (value or "").strip()
        before = "" if original.get(key) is None else str(original.get(key))

        if text == before:
            continue

        if key == "total" and text:
            text = float(text.replace(" ", "").replace(",", "."))   # 1 450,00 → 1450.0

        changes[key] = text or None

    return changes


def create_current_document_csv(fields, filename):

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow(["Document", "Field", "Value"])

    for key, value in fields.items():

        writer.writerow([
            filename,
            key,
            value
        ])

    return output.getvalue().encode("utf-8-sig")


def get_confidence(result):

    ocr = result.get("ocr", {})

    if not isinstance(ocr, dict):
        return None

    confidence = ocr.get("mean_confidence")

    if confidence is None:
        return None

    try:
        return float(confidence)
    except (ValueError, TypeError):
        return None


def display_status():

    if api_ok():
        st.success("● API Connected")
    else:
        st.error("● API Disconnected")


# ------------------------------------------------------------
# Workflow New Scan : Upload > Analyse > Résultats
# ------------------------------------------------------------

# True  : l'analyse démarre dès que le fichier est chargé
# False : l'utilisateur clique sur "Analyze Document"
AUTO_START_ANALYSIS = True

ALLOWED_TYPES = ["png", "jpg", "jpeg"]

# Étapes affichées pendant l'analyse (animation) et dans "Processing Steps"
SCAN_STEPS = [
    ("Image preprocessing", "Straightening and enhancing the image"),
    ("Text recognition", "Detecting and reading every text region"),
    ("Text reorganization", "Putting the text back in reading order"),
    ("Quality evaluation", "Measuring how reliable the reading is"),
    ("Information extraction", "Identifying the key fields"),
]

SCAN_STATE_KEYS = [
    "pending_file",
    "document_result",
    "edited_fields",
    "current_document_filename",
    "uploaded_file_bytes",
    "uploaded_filename",
]


def format_size(num_bytes):

    kb = num_bytes / 1024

    if kb >= 1024:
        return f"{kb / 1024:.1f} MB"

    return f"{kb:.1f} KB"


def normalize_confidence(confidence):
    """Ramène la confiance entre 0 et 1 (accepte aussi un pourcentage)."""

    if confidence is None:
        return None

    return confidence / 100 if confidence > 1 else confidence


def confidence_label(value):

    if value >= 0.85:
        return "High reliability"

    if value >= 0.65:
        return "Good reliability"

    return "Low reliability: please review the text carefully"


def reset_scan():
    """Revient à l'écran Upload (utilisé comme callback de bouton)."""

    for key in SCAN_STATE_KEYS:
        st.session_state.pop(key, None)

    st.session_state["scan_stage"] = "upload"
    st.session_state["uploader_key"] = (
        st.session_state.get("uploader_key", 0) + 1
    )


def get_current_fields(result):
    """Champs avec les corrections saisies par l'utilisateur (état des widgets)."""

    base = st.session_state.get("edited_fields", {})
    result_id = result.get("id", "new")

    return {
        key: st.session_state.get(f"field_{result_id}_{key}", value)
        for key, value in base.items()
    }


def workflow_stepper_html(stage):
    """Fil d'étapes en haut de la page : Upload > Analysis > Results."""

    labels = ["Upload", "Analysis", "Results"]

    index = {"upload": 0, "processing": 1, "results": 3}.get(stage, 0)

    parts = []

    for i, label in enumerate(labels):

        if i < index:
            css_class, mark = "done", "✓"
        elif i == index:
            css_class, mark = "active", str(i + 1)
        else:
            css_class, mark = "", str(i + 1)

        parts.append(
            f'<div class="wf-step {css_class}">'
            f'<div class="wf-dot">{mark}</div>'
            f'<div class="wf-label">{label}</div>'
            '</div>'
        )

        if i < len(labels) - 1:
            line_class = "done" if i < index else ""
            parts.append(f'<div class="wf-line {line_class}"></div>')

    return '<div class="wf-stepper">' + "".join(parts) + '</div>'


def processing_html(file_bytes, mime_type, filename):
    """Écran « Reading your document » (HTML sur une seule ligne par bloc)."""

    encoded = base64.b64encode(file_bytes).decode("utf-8")

    steps_html = "".join(
        '<div class="pstep">'
        f'<div class="pstep-icon"><span class="n">{number}</span>'
        '<span class="c">✓</span></div>'
        '<div>'
        f'<div class="pstep-title">{title}</div>'
        f'<div class="pstep-desc">{description}</div>'
        '</div>'
        '</div>'
        for number, (title, description) in enumerate(SCAN_STEPS, start=1)
    )

    return (
        '<div class="proc-stage">'
        '<div class="proc-thumb">'
        f'<img src="data:{mime_type};base64,{encoded}" />'
        '<div class="scan-beam"></div>'
        '</div>'
        '<div class="proc-title">Reading your document</div>'
        '<div class="proc-sub">DocuMind is analyzing every detail. '
        'This usually takes a few seconds.</div>'
        '</div>'
        '<div class="proc-card">'
        '<div class="proc-file">'
        '<div class="proc-file-icon">🧾</div>'
        '<div>'
        f'<div class="proc-file-name">{html.escape(filename)}</div>'
        f'<div class="proc-file-meta">{format_size(len(file_bytes))} · Upload complete</div>'
        '</div>'
        '</div>'
        '<div class="proc-labels">'
        '<span>Extracting information</span>'
        '<span class="live">Analyzing document...</span>'
        '</div>'
        '<div class="pbar"><div class="pbar-fill"></div></div>'
        f'<div class="psteps">{steps_html}</div>'
        '</div>'
    )


def render_scan_error(message):

    st.error(message)

    col_retry, col_other = st.columns(2)

    with col_retry:
        # Un clic relance le script : l'analyse est simplement relancée
        st.button(
            "Try again",
            type="primary",
            use_container_width=True,
            key="scan_retry"
        )

    with col_other:
        st.button(
            "Choose another file",
            use_container_width=True,
            key="scan_choose_other",
            on_click=reset_scan
        )


# ---------------- Écran 1 : Upload ----------------

def render_upload_stage():

    _, middle, _ = st.columns([1, 3, 1])

    with middle:

        st.markdown(
            '<div class="up-hero">'
            '<div class="up-icon">📤</div>'
            '<div class="up-title">Upload your document</div>'
            '<div class="up-sub">Invoices and receipts · PNG, JPG or JPEG</div>'
            '</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Upload a document",
            type=ALLOWED_TYPES,
            key=f"uploader_{st.session_state.get('uploader_key', 0)}",
            label_visibility="collapsed"
        )

        with st.expander("📷 Tips for a clear photo"):

            st.markdown(
                "- Place the document on a flat, contrasting surface\n"
                "- Use even lighting and avoid shadows or glare\n"
                "- Keep all four corners of the document in the frame\n"
                "- Hold the camera steady and parallel to the page"
            )

        if uploaded_file is None:
            return

        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
        mime_type = uploaded_file.type or "image/png"

        st.session_state["pending_file"] = {
            "bytes": file_bytes,
            "name": filename,
            "mime": mime_type,
        }

        st.session_state["uploaded_file_bytes"] = file_bytes
        st.session_state["uploaded_filename"] = filename

        if AUTO_START_ANALYSIS:

            st.session_state["scan_stage"] = "processing"
            st.rerun()

        # Mode manuel : aperçu + bouton
        st.success(
            f"Document uploaded: {filename} · {format_size(len(file_bytes))}"
        )

        st.image(file_bytes, use_container_width=True)

        if st.button(
            "Analyze Document",
            type="primary",
            use_container_width=True
        ):

            st.session_state["scan_stage"] = "processing"
            st.rerun()


# ---------------- Écran 2 : Analyse ----------------

def render_processing_stage():

    pending = st.session_state.get("pending_file")

    if not pending:
        st.session_state["scan_stage"] = "upload"
        st.rerun()

    file_bytes = pending["bytes"]
    filename = pending["name"]
    mime_type = pending["mime"]

    _, middle, _ = st.columns([1, 2, 1])

    with middle:

        # L'animation tourne dans le navigateur pendant que l'API travaille
        animation_box = st.empty()

        animation_box.markdown(
            processing_html(file_bytes, mime_type, filename),
            unsafe_allow_html=True
        )

        if not api_ok():

            animation_box.empty()

            render_scan_error(
                "The service is currently unavailable. Please try again later."
            )

            return

        result = None
        error_message = None

        try:

            result = send_document(file_bytes, filename)

        except ApiError as e:

            error_message = f"API Error: {e}"

        except Exception as e:

            error_message = f"Unexpected error: {e}"

        if error_message:

            animation_box.empty()

            render_scan_error(error_message)

            return

    # Succès : mêmes données qu'avant, puis passage à l'écran Résultats
    st.session_state["document_result"] = result

    fields = get_document_fields(result)

    st.session_state["edited_fields"] = {
        key: "" if value is None else str(value)
        for key, value in fields.items()
    }

    st.session_state["current_document_filename"] = filename
    st.session_state["scan_stage"] = "results"

    st.rerun()


# ---------------- Écran 3 : Résultats ----------------

def render_results_stage():

    result = st.session_state["document_result"]
    result_id = result.get("id", "new")

    filename = st.session_state.get("current_document_filename", "document")

    images = result.get("images", {})
    if not isinstance(images, dict):
        images = {}

    ocr_result = result.get("ocr", {})
    if not isinstance(ocr_result, dict):
        ocr_result = {}

    full_text = ocr_result.get("full_text", "") or ""

    confidence = normalize_confidence(get_confidence(result))
    confidence_text = f"{confidence:.1%}" if confidence is not None else "N/A"

    extracted_fields = get_document_fields(result)
    current_fields = get_current_fields(result)

    # ---------------- En-tête ----------------
    head_col, csv_col, txt_col, new_col = st.columns(
        [3.4, 1.25, 1.25, 1.25],
        gap="small"
    )

    with head_col:

        st.markdown(
            '<div class="res-title">Results</div>'
            '<div class="res-meta">'
            f'<span class="res-file">🧾 {html.escape(filename)}</span>'
            '<span class="badge ok">✓ Analysis complete</span>'
            f'<span class="badge">{confidence_text} confidence</span>'
            f'<span class="badge">{len(extracted_fields)} fields</span>'
            '</div>',
            unsafe_allow_html=True
        )

    with csv_col:

        st.download_button(
            label="Download CSV",
            data=(
                create_current_document_csv(current_fields, filename)
                if current_fields else b""
            ),
            file_name="document_extracted.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=not current_fields
        )

    with txt_col:

        st.download_button(
            label="Download TXT",
            data=full_text.encode("utf-8"),
            file_name="document_text.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not full_text
        )

    with new_col:

        st.button(
            "＋ New Scan",
            type="primary",
            use_container_width=True,
            on_click=reset_scan,
            key="new_scan_button"
        )

    # ---------------- Étapes réalisées ----------------
    chips = "".join(
        f'<span class="pipe-chip"><span class="ck">✓</span>{title}</span>'
        for title, _ in SCAN_STEPS
    )

    st.markdown(
        f'<div class="pipe-row">{chips}</div>',
        unsafe_allow_html=True
    )

    tab_result, tab_steps = st.tabs(["Result", "Processing Steps"])

    # ============================================================
    # Onglet 1 : Résultat (document + texte + champs)
    # ============================================================

    with tab_result:

        left_col, right_col = st.columns([1.1, 1], gap="large")

        with left_col:

            with st.container(border=True):

                st.markdown(
                    '<div class="card-label">Document</div>',
                    unsafe_allow_html=True
                )

                views = {}

                if images.get("original"):
                    views["Original"] = image_bytes(images["original"])
                elif st.session_state.get("uploaded_file_bytes"):
                    views["Original"] = st.session_state["uploaded_file_bytes"]

                if images.get("enhanced"):
                    views["Enhanced"] = image_bytes(images["enhanced"])

                if images.get("ocr_visualized"):
                    views["Detected text"] = image_bytes(images["ocr_visualized"])

                if views:

                    selected_view = st.radio(
                        "View",
                        list(views.keys()),
                        horizontal=True,
                        label_visibility="collapsed",
                        key=f"view_{result_id}"
                    )

                    st.image(views[selected_view], use_container_width=True)

                else:

                    st.info("No image available.")

        with right_col:

            with st.container(border=True):

                st.markdown(
                    '<div class="card-label">Extracted text</div>',
                    unsafe_allow_html=True
                )

                if full_text:

                    st.text_area(
                        "Extracted text",
                        value=full_text,
                        height=460,
                        disabled=True,
                        label_visibility="collapsed"
                    )

                else:

                    st.warning("No OCR text was detected.")

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        with st.container(border=True):

            st.markdown(
                '<div class="card-label">Extracted information</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Review and correct the extracted information before exporting."
            )

            edited_fields = st.session_state.get("edited_fields", {})

            if edited_fields:

                field_cols = st.columns(3)

                for index, (key, value) in enumerate(list(edited_fields.items())):

                    with field_cols[index % 3]:

                        edited_fields[key] = st.text_input(
                            key.replace("_", " ").title(),
                            value=str(value),
                            key=f"field_{result_id}_{key}"
                        )

                st.session_state["edited_fields"] = edited_fields

                if result.get("id") is not None and st.button(
                    "Save corrections", key=f"save_{result_id}"
                ):

                    try:
                        changes = changed_fields(get_document_fields(result), edited_fields)

                        if changes:
                            update_document(result["id"], changes)
                            st.success("Corrections saved.")
                        else:
                            st.info("No field was changed.")

                    except ValueError:
                        st.error("The total must be a number, for example 1450.00.")

                    except ApiError as e:
                        st.error(f"Unable to save the corrections: {e}")

            else:

                st.warning("No structured information was extracted.")

    # ============================================================
    # Onglet 2 : Processing Steps (visualisation de chaque étape)
    # ============================================================

    with tab_steps:

        st.caption(
            "Every step DocuMind performed on your document, with its output."
        )

        def step_header(number, title, description):

            st.markdown(
                '<div class="sstep-head">'
                f'<div class="sstep-num">{number}</div>'
                '<div>'
                f'<div class="sstep-title">{title}</div>'
                f'<div class="sstep-desc">{description}</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )

        # ---- 1. Prétraitement
        with st.container(border=True):

            step_header(1, *SCAN_STEPS[0])

            col_before, col_after = st.columns(2)

            with col_before:

                st.markdown("**Original**")

                if images.get("original"):
                    st.image(
                        image_bytes(images["original"]),
                        use_container_width=True
                    )
                else:
                    st.info("Original image unavailable.")

            with col_after:

                st.markdown("**Enhanced**")

                if images.get("enhanced"):
                    st.image(
                        image_bytes(images["enhanced"]),
                        use_container_width=True
                    )
                else:
                    st.info("Enhanced image unavailable.")

        # ---- 2. Reconnaissance du texte
        with st.container(border=True):

            step_header(2, *SCAN_STEPS[1])

            if images.get("ocr_visualized"):

                st.image(
                    image_bytes(images["ocr_visualized"]),
                    caption="Detected text regions",
                    use_container_width=True
                )

            else:

                st.warning("Text detection preview is not available.")

        # ---- 3. Réorganisation du texte
        with st.container(border=True):

            step_header(3, *SCAN_STEPS[2])

            if full_text:

                st.text_area(
                    "Recognized text",
                    value=full_text,
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"steps_text_{result_id}"
                )

            else:

                st.warning("No OCR text was detected.")

        # ---- 4. Évaluation de la qualité
        with st.container(border=True):

            step_header(4, *SCAN_STEPS[3])

            if confidence is not None:

                st.progress(min(max(confidence, 0.0), 1.0))

                st.markdown(
                    f"**Average confidence: {confidence_text}** · "
                    f"{confidence_label(confidence)}"
                )

            else:

                st.info("Confidence score unavailable.")

        # ---- 5. Extraction des informations
        with st.container(border=True):

            step_header(5, *SCAN_STEPS[4])

            if extracted_fields:

                details = get_field_details(result)

                st.dataframe(
                    pd.DataFrame({
                        "Field": [
                            key.replace("_", " ").title()
                            for key in extracted_fields.keys()
                        ],
                        "Value": [
                            "" if value is None else str(value)
                            for value in extracted_fields.values()
                        ],
                        "Confidence": [
                            f"{details[key].get('confidence', 0):.0%}"
                            if isinstance(details.get(key), dict) and details[key].get("value") is not None else ""
                            for key in extracted_fields.keys()
                        ],
                        "Source": [
                            details[key].get("source") or ""
                            if isinstance(details.get(key), dict) else ""
                            for key in extracted_fields.keys()
                        ],
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning("No structured information was extracted.")

        with st.expander("Document Details"):

            st.write("Document ID:", result.get("id", "N/A"))
            st.write("Filename:", result.get("filename", "N/A"))
            st.write("Confidence:", confidence_text)


DATE_KEYS = [
    "created_at", "processed_at", "uploaded_at",
    "timestamp", "date", "created", "datetime"
]

CONFIDENCE_KEYS = [
    "mean_confidence", "ocr_confidence", "confidence"
]

def kpi_card_html(label, value, caption="", value_class=""):
    """Carte d'indicateur (HTML sur une seule ligne par bloc)."""

    return (
        '<div class="kpi-card">'
        '<div>'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {value_class}">{value}</div>'
        f'<div class="kpi-caption">{caption}</div>'
        '</div>'
        '</div>'
    )


def find_key(rows, candidates):
    """Premier nom de colonne présent (et renseigné) parmi les candidats."""

    for row in rows:
        for key in candidates:
            if row.get(key) not in (None, ""):
                return key

    return None


def compute_dashboard_stats(documents):
    """Calcule les indicateurs du dashboard à partir de la liste des documents.

    Chaque indicateur reste à None si les données nécessaires n'existent pas.
    """

    stats = {
        "today": None,
        "avg_conf": None,
        "daily": None,
        "recent": None,
    }

    rows = [d for d in documents if isinstance(d, dict)]

    if not rows:
        return stats

    df = pd.DataFrame(rows)

    # ---- Dates : activité du jour, courbe, tri du plus récent au plus ancien
    date_key = find_key(rows, DATE_KEYS)
    sorted_df = df.iloc[::-1]

    if date_key:

        dates = pd.to_datetime(df[date_key], errors="coerce", utc=True)

        if dates.notna().any():

            today = pd.Timestamp.now(tz="UTC").date()

            stats["today"] = int((dates.dt.date == today).sum())

            daily = (
                dates.dropna().dt.date
                .value_counts()
                .sort_index()
                .tail(14)
            )
            daily.index = daily.index.astype(str)
            stats["daily"] = daily.rename("Documents")

            sorted_df = (
                df.assign(_sort=dates)
                .sort_values("_sort", ascending=False)
                .drop(columns="_sort")
            )

    stats["recent"] = sorted_df.head(5)

    # ---- Confiance moyenne
    conf_key = find_key(rows, CONFIDENCE_KEYS)

    if conf_key:

        mean_value = pd.to_numeric(df[conf_key], errors="coerce").mean()

        if pd.notna(mean_value):
            stats["avg_conf"] = (
                f"{mean_value:.1f}%" if mean_value > 1 else f"{mean_value:.1%}"
            )

    return stats


def sidebar_status_html(is_online):
    """Carte de statut système de la sidebar."""

    if is_online:
        pill = (
            '<span class="sb-pill online">'
            '<span class="sb-pill-dot"></span>Online</span>'
        )
    else:
        pill = (
            '<span class="sb-pill offline">'
            '<span class="sb-pill-dot"></span>Offline</span>'
        )

    return (
        '<div class="sb-card">'
        '<div class="sb-row"><span class="sb-key">Service</span>'
        f'{pill}</div>'
        '</div>'
    )


# ============================================================
# PARTIE 4 : SIDEBAR
# ============================================================

NAV_ICONS = {
    "Dashboard": "",
    "New Scan": "",
    "Documents": "",
    "Export Data": "",
}

with st.sidebar:

    logo_light = load_asset_b64("logo_full_light.png")

    if logo_light:

        st.markdown(
            '<div class="sb-brand-logo">'
            f'<img src="data:image/png;base64,{logo_light}" alt="DocuMind AI" />'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        # Plan B : marque en texte si assets/logo_full_light.png est absent
        st.markdown(
            '<div class="sb-brand">'
            '<div class="sb-logo">📄</div>'
            '<div>'
            '<div class="sb-brand-name">DocuMind AI</div>'
            '<div class="sb-brand-tag">Document Intelligence</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="sb-section">Menu</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "New Scan",
            "Documents",
            "Export Data"
        ],
        format_func=lambda name: f"{NAV_ICONS[name]}  {name}",
        label_visibility="collapsed"
    )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="sb-section">System Status</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        sidebar_status_html(api_ok()),
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sb-footer">'
        f'© {datetime.now().year} DocuMind AI<br>'
        'All rights reserved'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# PARTIE 5 : DASHBOARD
# ============================================================

if page == "Dashboard":

    documents = get_documents()
    total_documents = len(documents)
    service_online = api_ok()
    stats = compute_dashboard_stats(documents)

    # ---------------- Bandeau d'accueil ----------------
    st.markdown(
        '<div class="dash-hero">'
        f'<div class="dash-eyebrow">{datetime.now().strftime("%A, %B %d, %Y")}</div>'
        '<div class="dash-title">Dashboard</div>'
        '<div class="dash-sub">'
        'Follow your document processing activity at a glance.'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # ---------------- Indicateurs ----------------
    cards = [
        kpi_card_html(
            "Total Documents", str(total_documents), "All time"
        )
    ]

    if stats["today"] is not None:
        cards.append(
            kpi_card_html(
                "Processed Today", str(stats["today"]), "Since midnight"
            )
        )

    if stats["avg_conf"] is not None:
        cards.append(
            kpi_card_html(
                "Avg. Confidence", stats["avg_conf"], "Across all documents"
            )
        )

    if service_online:
        cards.append(
            kpi_card_html(
                "Service", "Operational", "All systems normal", "ok"
            )
        )
    else:
        cards.append(
            kpi_card_html(
                "Service", "Unavailable", "Please try again later", "down"
            )
        )

    kpi_cols = st.columns(len(cards), gap="medium")

    for col, card in zip(kpi_cols, cards):
        with col:
            st.markdown(card, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # ---------------- Documents récents + guide rapide ----------------
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:

        with st.container(border=True):

            st.markdown("##### Recent Documents")

            if stats["recent"] is not None and not stats["recent"].empty:

                st.dataframe(
                    stats["recent"],
                    use_container_width=True,
                    hide_index=True
                )

            elif documents:

                st.dataframe(
                    list(reversed(documents[-5:])),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.markdown(
                    '<div class="empty-state">'
                    '<div class="empty-icon">📭</div>'
                    '<div class="empty-title">No documents yet</div>'
                    '<div>Open <b>New Scan</b> in the menu to process '
                    'your first invoice or receipt.</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

    with right_col:

        with st.container(border=True):

            st.markdown("##### Quick Guide")

            st.markdown(
                '<div class="step">'
                '<div class="step-num">1</div>'
                '<div><div class="step-title">Upload</div>'
                '<div class="step-text">Add an invoice or receipt image from '
                'the New Scan page.</div></div>'
                '</div>'
                '<div class="step">'
                '<div class="step-num">2</div>'
                '<div><div class="step-title">Analyze</div>'
                '<div class="step-text">DocuMind reads the document and '
                'extracts the key information.</div></div>'
                '</div>'
                '<div class="step">'
                '<div class="step-num">3</div>'
                '<div><div class="step-title">Review &amp; export</div>'
                '<div class="step-text">Check the fields, correct them if '
                'needed and download a CSV.</div></div>'
                '</div>'
                '<div class="tip-card">💡 <b>Tip:</b> use a flat, well-lit '
                'photo with the four corners of the document visible.</div>',
                unsafe_allow_html=True
            )

    # ---------------- Activité ----------------
    if stats["daily"] is not None:

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

        with st.container(border=True):

            st.markdown("##### Activity")
            st.caption("Documents processed per day (last 14 days with activity)")

            st.bar_chart(
                stats["daily"],
                color="#0E8A6A",
                height=260
            )


# ============================================================
# PARTIE 6 : NEW SCAN
# ============================================================

elif page == "New Scan":

    if "scan_stage" not in st.session_state:
        st.session_state["scan_stage"] = "upload"

    stage = st.session_state["scan_stage"]

    # Sécurité : pas de résultats sans analyse
    if stage == "results" and "document_result" not in st.session_state:
        stage = "upload"
        st.session_state["scan_stage"] = stage

    st.markdown(workflow_stepper_html(stage), unsafe_allow_html=True)

    if stage == "processing":
        render_processing_stage()

    elif stage == "results":
        render_results_stage()

    else:
        render_upload_stage()


# ============================================================
# PARTIE 7 : DOCUMENTS
# ============================================================

elif page == "Documents":

    st.title("Document History")

    st.markdown(
        "View all documents previously processed by the platform."
    )

    st.divider()

    if st.button("Refresh Documents"):

        st.session_state["documents"] = get_documents()

    if "documents" not in st.session_state:

        st.session_state["documents"] = get_documents()

    documents = st.session_state["documents"]

    if documents:

        st.success(
            f"{len(documents)} document(s) found."
        )

        st.dataframe(
            documents,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No documents found.")


# ============================================================
# PARTIE 8 : EXPORT DATA
# ============================================================

elif page == "Export Data":

    st.title("Export Data")

    st.markdown(
        "Export the information extracted from all processed documents."
    )

    st.divider()

    st.subheader("Export All Documents")

    st.markdown("""
    Generate a CSV file containing the data stored in the database.
    """)

    if st.button(
        "Prepare CSV Export",
        type="primary"
    ):

        try:

            with st.spinner("Preparing CSV export..."):

                csv_data = export_csv()

                st.session_state["global_csv"] = csv_data

            st.success("CSV export successfully prepared.")

        except ApiError as e:

            st.error(f"Export error: {e}")

        except Exception as e:

            st.error(f"Unexpected error: {e}")

    if "global_csv" in st.session_state:

        st.download_button(
            label="Download All Documents CSV",
            data=st.session_state["global_csv"],
            file_name="all_documents.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# PARTIE 9 : FOOTER
# ============================================================

st.divider()

footer_icon = load_asset_b64("logo_icon.png")

footer_logo_html = (
    f'<img src="data:image/png;base64,{footer_icon}" '
    'style="height:34px; margin-bottom:8px;" /><br>'
    if footer_icon else ""
)

st.markdown(
    '<div style="text-align:center; color:#64788A; padding:15px;">'
    f'{footer_logo_html}'
    f'© {datetime.now().year} DocuMind AI · Intelligent Document Processing'
    '</div>',
    unsafe_allow_html=True
)