"""
E-Scooter Digital Shadow Dashboard
====================================
Reads live state from sensor_broker.py via shared_state.json.
Does NOT run ML models — broker handles that.
Does NOT send to Unity — broker handles that.

Run order:
    1. python sensor_broker.py your_scenario.csv
    2. streamlit run app.py

Required folder structure:
    Models/           <- trained model files
    shared_state.json <- written by sensor_broker.py (auto-created)
    styles.py
    models.py         <- only used for constants, not for inference here
    charts.py
    state.py
    app.py            <- this file
    sensor_broker.py  <- runs models, feeds Unity + this dashboard
"""

import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from styles import inject_css
from models import (
    TEMP_WARN, TEMP_CRITICAL,
    SOC_WARN, SOC_CRITICAL,
    SCOOTER_MASS, SCOOTER_BATTERY_WH,
)
from charts import (
    make_gauge, make_soc_bar, metric_card,
    make_speed_throttle_regen_chart,
    make_battery_consumption_chart,
    make_regen_detail_chart,
    make_range_estimation_chart,
)
from state import init_history, append_history

# ─────────────────────────────────────────────
#  SHARED STATE FILE PATH
#  Must match the path in sensor_broker.py
# ─────────────────────────────────────────────
STATE_FILE = "shared_state.json"

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="E-Scooter Digital Shadow",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  ENHANCED GLOBAL CSS — Premium dark-tech aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Root design tokens ─────────────────── */
:root {
    --bg-base:        #080d14;
    --bg-card:        #0d1520;
    --bg-card-hover:  #111e2e;
    --bg-panel:       #0a1119;
    --border-dim:     #1a2a3a;
    --border-glow:    #00d4ff33;
    --border-accent:  #00d4ff66;

    --cyan:           #00d4ff;
    --cyan-dim:       #00d4ff55;
    --green:          #00f5a0;
    --green-dim:      #00f5a022;
    --amber:          #ffc94d;
    --amber-dim:      #ffc94d22;
    --red:            #ff4560;
    --red-dim:        #ff456022;
    --gold:           #ffd700;

    --text-primary:   #e8f4ff;
    --text-secondary: #7a9bb5;
    --text-dim:       #3d5a6e;

    --font-display:   'Syne', sans-serif;
    --font-mono:      'DM Mono', monospace;
    --font-code:      'Space Mono', monospace;

    --radius-sm:      6px;
    --radius-md:      12px;
    --radius-lg:      18px;

    --shadow-card:    0 4px 24px rgba(0,0,0,0.5), 0 0 0 1px var(--border-dim);
    --shadow-glow:    0 0 20px rgba(0,212,255,0.12);
    --shadow-glow-g:  0 0 20px rgba(0,245,160,0.12);
}

/* ── Global resets ──────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-base) !important;
    font-family: var(--font-mono);
    color: var(--text-primary);
}

[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border-dim) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* Remove default streamlit padding mess */
.block-container {
    padding: 0 2rem 2rem 2rem !important;
    max-width: 100% !important;
}

/* ── Header ─────────────────────────────── */
.ds-header {
    background: linear-gradient(135deg, #0a1525 0%, #0d1e30 100%);
    border-bottom: 1px solid var(--border-dim);
    border-radius: 0 0 var(--radius-lg) var(--radius-lg);
    padding: 28px 36px 24px;
    margin: -1rem -2rem 2rem -2rem;
    position: relative;
    overflow: hidden;
}

.ds-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg,
        transparent 0%,
        var(--cyan) 30%,
        var(--green) 70%,
        transparent 100%);
}

.ds-header::after {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(0,212,255,0.06) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}

.ds-title {
    font-family: var(--font-display) !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    color: var(--text-primary) !important;
    margin: 0 0 4px 0 !important;
    line-height: 1.1 !important;
}

.ds-title span {
    color: var(--cyan);
}

.ds-subtitle {
    font-family: var(--font-code) !important;
    font-size: 0.68rem !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
    margin: 0 !important;
}

.ds-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(0,245,160,0.08);
    border: 1px solid rgba(0,245,160,0.25);
    border-radius: 999px;
    padding: 6px 16px;
    font-family: var(--font-code);
    font-size: 0.72rem;
    color: var(--green);
    letter-spacing: 0.12em;
}

.ds-status-pill::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--green);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--green);
    animation: pulse-dot 2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px var(--green); }
    50%       { opacity: 0.5; box-shadow: 0 0 12px var(--green); }
}

.ds-reads-from {
    font-family: var(--font-code);
    font-size: 0.62rem;
    color: var(--text-dim);
    letter-spacing: 0.14em;
    text-align: right;
    margin-top: 6px;
    text-transform: uppercase;
}

/* ── Metric cards ───────────────────────── */
.mc-wrap {
    background: var(--bg-card);
    border: 1px solid var(--border-dim);
    border-radius: var(--radius-md);
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.25s, box-shadow 0.25s;
    height: 100%;
}

.mc-wrap:hover {
    border-color: var(--border-accent);
    box-shadow: var(--shadow-glow);
}

.mc-wrap::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--cyan-dim), transparent);
    opacity: 0.6;
}

.mc-label {
    font-family: var(--font-code);
    font-size: 0.6rem;
    color: var(--text-dim);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin: 0 0 8px 0;
}

.mc-value {
    font-family: var(--font-display);
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
    margin: 0;
}

.mc-unit {
    font-family: var(--font-code);
    font-size: 0.72rem;
    color: var(--text-secondary);
    margin-left: 4px;
    font-weight: 300;
}

.mc-sub {
    font-family: var(--font-code);
    font-size: 0.65rem;
    color: var(--text-secondary);
    margin-top: 8px;
    letter-spacing: 0.05em;
}

.mc-wrap.status-danger  { border-left: 3px solid var(--red);   }
.mc-wrap.status-warning { border-left: 3px solid var(--amber); }
.mc-wrap.status-good    { border-left: 3px solid var(--green); }

.mc-wrap.status-danger  .mc-value { color: var(--red);   }
.mc-wrap.status-warning .mc-value { color: var(--amber); }
.mc-wrap.status-good    .mc-value { color: var(--green); }

/* ── Scenario info bar ──────────────────── */
.si-card {
    background: var(--bg-card);
    border: 1px solid var(--border-dim);
    border-radius: var(--radius-md);
    padding: 14px 18px;
    text-align: center;
}

.si-label {
    font-family: var(--font-code);
    font-size: 0.58rem;
    color: var(--text-dim);
    letter-spacing: 0.22em;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.si-value {
    font-family: var(--font-display);
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--cyan);
}

.si-unit {
    font-family: var(--font-code);
    font-size: 0.65rem;
    color: var(--text-secondary);
    margin-left: 3px;
}

.si-sub {
    font-family: var(--font-code);
    font-size: 0.6rem;
    color: var(--text-dim);
    margin-top: 5px;
    letter-spacing: 0.08em;
}

/* ── Alert banners ──────────────────────── */
.banner-base {
    border-radius: var(--radius-sm);
    padding: 12px 20px;
    font-family: var(--font-code);
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 8px 0 16px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}

.banner-ok {
    background: rgba(0,245,160,0.06);
    border: 1px solid rgba(0,245,160,0.2);
    color: var(--green);
}

.banner-warn {
    background: rgba(255,201,77,0.06);
    border: 1px solid rgba(255,201,77,0.25);
    color: var(--amber);
}

.banner-alert {
    background: rgba(255,69,96,0.08);
    border: 1px solid rgba(255,69,96,0.3);
    color: var(--red);
    animation: alert-pulse 1.5s ease-in-out infinite;
}

@keyframes alert-pulse {
    0%, 100% { box-shadow: none; }
    50%       { box-shadow: 0 0 16px rgba(255,69,96,0.2); }
}

/* ── Section headers ────────────────────── */
.section-hdr {
    font-family: var(--font-display);
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--cyan);
    letter-spacing: 0.22em;
    text-transform: uppercase;
    margin: 28px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 12px;
}

.section-hdr::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border-dim), transparent);
}

/* ── Progress bar override ──────────────── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--cyan), var(--green)) !important;
    border-radius: 4px !important;
}

.stProgress > div > div > div {
    background: var(--bg-card) !important;
    border-radius: 4px !important;
    border: 1px solid var(--border-dim) !important;
}

/* ── Sidebar styles ─────────────────────── */
.sb-section-title {
    font-family: var(--font-display);
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--cyan);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border-dim);
    padding-bottom: 8px;
    margin-bottom: 12px;
}

.sb-step {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--text-secondary);
    line-height: 2.0;
    letter-spacing: 0.04em;
}

.sb-step b { color: var(--green); }

.sb-code {
    font-family: var(--font-code);
    font-size: 0.68rem;
    color: var(--cyan);
    background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.12);
    border-radius: 4px;
    padding: 3px 8px;
    display: inline-block;
    margin: 2px 0;
}

.sb-warn {
    font-family: var(--font-code);
    font-size: 0.68rem;
    color: var(--amber);
    background: rgba(255,201,77,0.05);
    border: 1px solid rgba(255,201,77,0.15);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
    margin-top: 6px;
    line-height: 1.8;
}

.sb-model-row {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    color: var(--text-secondary);
    line-height: 1.9;
    letter-spacing: 0.02em;
}

.sb-model-row b { color: var(--text-primary); }

.sb-model-row .arrow {
    color: var(--text-dim);
    margin: 0 4px;
}

.sb-green-note {
    font-family: var(--font-code);
    font-size: 0.67rem;
    color: var(--green);
    margin-top: 10px;
    background: rgba(0,245,160,0.05);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
    line-height: 1.8;
}

.sb-divider {
    border: none;
    border-top: 1px solid var(--border-dim);
    margin: 18px 0;
}

/* ── Waiting screen ─────────────────────── */
.wait-box {
    background: var(--bg-card);
    border: 1px solid rgba(255,201,77,0.25);
    border-radius: var(--radius-lg);
    padding: 60px 48px;
    text-align: center;
    margin-top: 40px;
    position: relative;
    overflow: hidden;
}

.wait-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--amber), transparent);
}

.wait-icon {
    font-size: 3rem;
    margin-bottom: 20px;
    animation: float 3s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0); }
    50%       { transform: translateY(-8px); }
}

.wait-title {
    font-family: var(--font-display);
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--amber);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 16px;
}

.wait-body {
    font-family: var(--font-mono);
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 2.4;
}

/* ── Summary / trip complete ────────────── */
.trip-complete-banner {
    background: linear-gradient(135deg, #0a1e35 0%, #0d2030 100%);
    border: 1px solid rgba(0,212,255,0.25);
    border-radius: var(--radius-lg);
    padding: 24px 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}

.trip-complete-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--green), transparent);
}

.trip-complete-title {
    font-family: var(--font-display);
    font-size: 1.5rem;
    font-weight: 800;
    color: var(--cyan);
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin: 0 0 6px 0;
}

.trip-complete-meta {
    font-family: var(--font-code);
    font-size: 0.7rem;
    color: var(--text-secondary);
    letter-spacing: 0.12em;
}

/* ── Download button ────────────────────── */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(0,245,160,0.1)) !important;
    border: 1px solid rgba(0,212,255,0.35) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-display) !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    border-radius: var(--radius-md) !important;
    padding: 14px 24px !important;
    transition: all 0.25s !important;
}

.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(0,212,255,0.25), rgba(0,245,160,0.18)) !important;
    border-color: var(--cyan) !important;
    box-shadow: var(--shadow-glow) !important;
    transform: translateY(-1px) !important;
}

/* ── Plotly chart containers ────────────── */
.js-plotly-plot {
    border-radius: var(--radius-md) !important;
}

/* ── Streamlit info boxes ───────────────── */
.stAlert {
    background: var(--bg-card) !important;
    border-color: var(--border-dim) !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
    color: var(--text-secondary) !important;
}

/* ── Scrollbar ──────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border-dim); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-dim); }
</style>
""", unsafe_allow_html=True)

inject_css()

# ─────────────────────────────────────────────
#  READ SHARED STATE FROM BROKER
# ─────────────────────────────────────────────
def read_broker_state():
    """
    Reads the latest state written by sensor_broker.py.
    Returns None if file doesn't exist or broker hasn't started yet.
    """
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


def broker_is_running():
    """Check if broker has written a recent state (within last 5 seconds)."""
    state = read_broker_state()
    if state is None:
        return False
    ts = state.get("timestamp", 0)
    return (time.time() - ts) < 5.0


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="ds-header">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">
        <div>
            <p class="ds-title">E-Scooter <span>Digital Shadow</span></p>
            <p class="ds-subtitle">⚡ &nbsp; Live Monitoring &nbsp;·&nbsp; Broker-Driven &nbsp;·&nbsp; Unity + Dashboard in Sync</p>
        </div>
        <div style="text-align:right;">
            <div class="ds-status-pill">Dashboard Online</div>
            <p class="ds-reads-from">Reads from sensor_broker.py</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sb-section-title">How To Run</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="sb-step">
        <b>Step 1</b> — Open Unity → Press Play<br>
        <b>Step 2</b> — Run the broker:<br>
        <span class="sb-code">python sensor_broker.py your_file.csv</span><br>
        <b>Step 3</b> — This dashboard auto-updates
    </div>
    <div class="sb-warn">
        ⚠ Do NOT run simulation from this page.<br>
        Broker controls everything.
    </div>
    <hr class="sb-divider">
    """, unsafe_allow_html=True)

    st.markdown('<p class="sb-section-title">Model Pipeline</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="sb-model-row">
        <b>Controller</b> — XGBoost<br>
        <span style="color:#3d5a6e;">└</span> throttle <span class="arrow">→</span> u_d, u_q<br><br>
        <b>Motor</b> — LSTM <span style="color:#3d5a6e;font-size:0.64rem;">(seq=50)</span><br>
        <span style="color:#3d5a6e;">└</span> u_d, u_q <span class="arrow">→</span> i, torque, RPM, T<br><br>
        <b>Dynamics</b> — LSTM <span style="color:#3d5a6e;font-size:0.64rem;">(seq=150)</span><br>
        <span style="color:#3d5a6e;">└</span> 15 s history <span class="arrow">→</span> velocity, accel<br><br>
        <b>Range</b> — LSTM <span style="color:#3d5a6e;font-size:0.64rem;">(seq=200)</span><br>
        <span style="color:#3d5a6e;">└</span> 20 s history <span class="arrow">→</span> SoC, remaining km
    </div>
    <div class="sb-green-note">
        ✓ All models run in sensor_broker.py<br>
        ✓ Dashboard only reads results.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  BROKER STATUS CHECK
# ─────────────────────────────────────────────
broker_state = read_broker_state()

if broker_state is None:
    st.markdown("""
    <div class="wait-box">
        <div class="wait-icon">⏳</div>
        <div class="wait-title">Waiting for sensor_broker.py to start</div>
        <div class="wait-body">
            Open a terminal and run:<br>
            <code style="font-family:'Space Mono',monospace;font-size:0.8rem;
                         color:#00d4ff;background:rgba(0,212,255,0.07);
                         border:1px solid rgba(0,212,255,0.15);border-radius:6px;
                         padding:4px 12px;display:inline-block;margin-top:8px;">
                python sensor_broker.py your_scenario.csv
            </code><br><br>
            <span style="color:#3d5a6e;font-size:0.75rem;letter-spacing:0.1em;">
                This dashboard will automatically update once the broker starts.
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    time.sleep(1)
    st.rerun()

# ─────────────────────────────────────────────
#  SCENARIO INFO BAR
# ─────────────────────────────────────────────
scenario_name = broker_state.get("scenario_name", "Unknown Scenario")
total_steps   = broker_state.get("total_steps", 0)
soc_init      = broker_state.get("soc_init", 80.0)
current_step  = broker_state.get("current_step", 0)
sim_complete  = broker_state.get("sim_complete", False)

elapsed     = broker_state.get("elapsed_s", current_step * 0.1)
data_src    = broker_state.get("data_source", "csv")

def _si_card(label, value, unit="", sub=""):
    return f"""
    <div class="si-card">
        <div class="si-label">{label}</div>
        <div class="si-value">{value}<span class="si-unit">{unit}</span></div>
        <div class="si-sub">{sub}</div>
    </div>
    """

i1, i2, i3, i4, i5 = st.columns(5)
with i1: st.markdown(_si_card("Scenario",  scenario_name[:14], sub="Live"), unsafe_allow_html=True)
with i2: st.markdown(_si_card("Progress",  f"{current_step:,}", "steps", f"of {total_steps:,} total"), unsafe_allow_html=True)
with i3: st.markdown(_si_card("Starting SOC", f"{soc_init:.0f}", "%", "From broker"), unsafe_allow_html=True)
with i4: st.markdown(_si_card("Elapsed", f"{elapsed:.1f}", "s", f"{elapsed/60:.1f} min"), unsafe_allow_html=True)
with i5: st.markdown(_si_card("Data Source", data_src.upper(), sub="CSV / ESP32"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PROGRESS BAR
# ─────────────────────────────────────────────
if total_steps > 0:
    pct = min(int(current_step / total_steps * 100), 100)
    if sim_complete:
        st.progress(100, text="✓  Simulation complete — showing final state")
    else:
        st.progress(pct,
            text=f"Running… {current_step:,} / {total_steps:,} steps ({pct}%)")
else:
    st.progress(0, text="Waiting for broker…")

# ─────────────────────────────────────────────
#  ALERT BANNERS
# ─────────────────────────────────────────────
pm_temp = broker_state.get("motor_temp", 25.0)
soc     = broker_state.get("soc", 100.0)
rem_km  = broker_state.get("remaining_range", 35.0)

ahtml = ""
if pm_temp >= TEMP_CRITICAL:
    ahtml += (f'<div class="banner-base banner-alert">'
              f'🔴 &nbsp; CRITICAL: Rotor temp {pm_temp:.1f} °C — reduce throttle immediately'
              f'</div>')
elif pm_temp >= TEMP_WARN:
    ahtml += (f'<div class="banner-base banner-warn">'
              f'⚠️ &nbsp; WARNING: Rotor temp {pm_temp:.1f} °C — approaching thermal limit'
              f'</div>')

if soc <= SOC_CRITICAL:
    ahtml += (f'<div class="banner-base banner-alert">'
              f'🔴 &nbsp; BATTERY CRITICAL: {soc:.1f}% — {rem_km:.1f} km left'
              f'</div>')
elif soc <= SOC_WARN:
    ahtml += (f'<div class="banner-base banner-warn">'
              f'⚠️ &nbsp; LOW BATTERY: {soc:.1f}% — {rem_km:.1f} km remaining'
              f'</div>')

if not ahtml:
    ahtml = (f'<div class="banner-base banner-ok">'
             f'✓ &nbsp; All systems nominal — {rem_km:.1f} km range remaining'
             f'</div>')

st.markdown(ahtml, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LIVE METRIC CARDS  (uses metric_card from charts.py unchanged)
# ─────────────────────────────────────────────
speed   = broker_state.get("speed", 0.0)
rpm     = broker_state.get("rpm", 0.0)
torque  = broker_state.get("torque", 0.0)
accel   = broker_state.get("accel", 0.0)
stator  = broker_state.get("stator_temp", 25.0)
v_phase = broker_state.get("v_phase", 0.0)
u_d     = broker_state.get("u_d", 0.0)
u_q     = broker_state.get("u_q", 0.0)
duty    = broker_state.get("duty_cycle", 0.0)
i_q     = broker_state.get("i_q", 0.0)

pm_s  = ("danger"  if pm_temp >= TEMP_CRITICAL else
         "warning" if pm_temp >= TEMP_WARN     else "normal")
soc_s = ("danger"  if soc <= SOC_CRITICAL else
         "warning" if soc <= SOC_WARN      else "good")

st.markdown('<p class="section-hdr">Live Telemetry</p>', unsafe_allow_html=True)

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1: st.markdown(metric_card("VEHICLE SPEED",
                      f"{speed:.1f}", "km/h",
                      f"Accel: {accel:+.2f} m/s²"),
                      unsafe_allow_html=True)
with c2: st.markdown(metric_card("MOTOR RPM",
                      f"{rpm:.0f}", "RPM",
                      f"Torque: {torque:.1f} Nm"),
                      unsafe_allow_html=True)
with c3: st.markdown(metric_card("ROTOR TEMP",
                      f"{pm_temp:.1f}", "°C",
                      f"Stator: {stator:.1f} °C",
                      status=pm_s), unsafe_allow_html=True)
with c4: st.markdown(metric_card("BATTERY SOC",
                      f"{soc:.1f}", "%",
                      f"Range: {rem_km:.1f} km",
                      status=soc_s), unsafe_allow_html=True)
with c5: st.markdown(metric_card("PHASE VOLTAGE",
                      f"{v_phase:.1f}", "V",
                      f"u_d: {u_d:.1f}  u_q: {u_q:.1f}"),
                      unsafe_allow_html=True)
with c6: st.markdown(metric_card("DUTY CYCLE",
                      f"{duty*100:.1f}", "%",
                      f"I_q: {i_q:.1f} A"),
                      unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  GAUGES
# ─────────────────────────────────────────────
st.markdown('<p class="section-hdr">Gauges</p>', unsafe_allow_html=True)

g1, g2, g3, g4, g5 = st.columns(5)
with g1: st.plotly_chart(
    make_gauge(speed, "SPEED", 0, 80, "km/h"),
    use_container_width=True, key="g_spd")
with g2: st.plotly_chart(
    make_gauge(rpm, "MOTOR RPM", 0, 6000, "RPM"),
    use_container_width=True, key="g_rpm")
with g3: st.plotly_chart(
    make_gauge(pm_temp, "ROTOR TEMP", 0, 130, "°C",
               warn=TEMP_WARN, critical=TEMP_CRITICAL,
               color="#ff4560"),
    use_container_width=True, key="g_tmp")
with g4: st.plotly_chart(
    make_gauge(soc, "BATTERY SOC", 0, 100, "%",
               warn=SOC_WARN, critical=SOC_CRITICAL,
               color="#00f5a0"),
    use_container_width=True, key="g_soc")
with g5: st.plotly_chart(
    make_gauge(abs(torque), "TORQUE", 0, 250, "Nm",
               color="#ffd700"),
    use_container_width=True, key="g_trq")

# ─────────────────────────────────────────────
#  SOC BAR + SECONDARY METRICS
# ─────────────────────────────────────────────
rb1, rb2, rb3 = st.columns([3, 1, 1])
with rb1:
    st.plotly_chart(make_soc_bar(soc),
                    use_container_width=True, key="soc_bar")
with rb2:
    st.markdown(metric_card("REMAINING RANGE",
                 f"{rem_km:.1f}", "km",
                 f"At {speed:.0f} km/h"),
                 unsafe_allow_html=True)
with rb3:
    energy_norm = broker_state.get("energy_norm", 0.0)
    e_mwh = abs(energy_norm) * SCOOTER_MASS * 1000
    st.markdown(metric_card("ENERGY / STEP",
                 f"{e_mwh:.2f}", "mWh",
                 "Scooter normalised"),
                 unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LIVE HISTORY CHARTS
# ─────────────────────────────────────────────
st.markdown('<p class="section-hdr">Live Graphs</p>', unsafe_allow_html=True)

history = broker_state.get("history", None)

if history and len(history.get("step", [])) > 5:
    st.plotly_chart(
        make_speed_throttle_regen_chart(history),
        use_container_width=True, key="lg1")
    st.plotly_chart(
        make_battery_consumption_chart(history),
        use_container_width=True, key="lg2")
    st.plotly_chart(
        make_regen_detail_chart(history),
        use_container_width=True, key="lg3")
    st.plotly_chart(
        make_range_estimation_chart(history),
        use_container_width=True, key="lg4")
else:
    st.info("📡  Graphs will appear after a few seconds of simulation data…")

# ─────────────────────────────────────────────
#  FINAL SUMMARY (only shown when sim_complete)
# ─────────────────────────────────────────────
if sim_complete:
    summary      = broker_state.get("summary", None)
    full_history = broker_state.get("full_history", None)

    if summary and full_history:
        s = summary
        regen_pct = (s.get("regen_recovered_wh", 0) /
                     max(s.get("energy_consumed_wh", 0.001), 0.001) * 100)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="trip-complete-banner">
            <div class="trip-complete-title">
                ✓ &nbsp; Trip Complete — {s.get("scenario_name", "")}
            </div>
            <div class="trip-complete-meta">
                {s.get("total_steps",0):,} steps &nbsp;·&nbsp;
                {s.get("duration_s",0):.0f} s &nbsp;·&nbsp;
                {s.get("duration_s",0)/60:.1f} minutes simulated
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<p class="section-hdr">Trip Summary</p>', unsafe_allow_html=True)

        sm1, sm2, sm3, sm4, sm5, sm6 = st.columns(6)
        with sm1: st.markdown(metric_card("DISTANCE",
                               f"{s.get('total_distance_km',0):.2f}", "km",
                               f"Avg: {s.get('avg_speed_kmh',0):.1f} km/h"),
                               unsafe_allow_html=True)
        with sm2: st.markdown(metric_card("SOC USED",
                               f"{s.get('soc_consumed_pct',0):.1f}", "%",
                               f"Final: {s.get('soc_final',0):.1f}%",
                               status="warning" if s.get("soc_consumed_pct",0) > 50 else "normal"),
                               unsafe_allow_html=True)
        with sm3: st.markdown(metric_card("ENERGY USED",
                               f"{s.get('energy_consumed_wh',0):.1f}", "Wh",
                               f"Eff: {s.get('avg_efficiency_wh_km',0):.1f} Wh/km"),
                               unsafe_allow_html=True)
        with sm4: st.markdown(metric_card("REGEN RECOVERED",
                               f"{s.get('regen_recovered_wh',0):.2f}", "Wh",
                               f"Net: {s.get('net_energy_wh',0):.1f} Wh",
                               status="good"), unsafe_allow_html=True)
        with sm5:
            pk   = s.get("peak_rotor_temp", 0)
            tp_s = ("danger"  if pk >= TEMP_CRITICAL else
                    "warning" if pk >= TEMP_WARN     else "normal")
            st.markdown(metric_card("PEAK ROTOR TEMP",
                         f"{pk:.1f}", "°C",
                         f">{TEMP_WARN:.0f} °C: {s.get('time_above_warn_s',0):.0f} s",
                         status=tp_s), unsafe_allow_html=True)
        with sm6: st.markdown(metric_card("FINAL RANGE",
                               f"{s.get('final_range_km',0):.1f}", "km",
                               "Estimated remaining",
                               status=("danger"  if s.get("final_range_km",0) < 5  else
                                       "warning" if s.get("final_range_km",0) < 10 else "good")),
                               unsafe_allow_html=True)

        # ── EXPORT ──────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-hdr">Export Results</p>', unsafe_allow_html=True)

        zip_buffer = io.BytesIO()
        h = full_history

        df_sim = pd.DataFrame({
            "step":            h.get("step", []),
            "speed_kmh":       h.get("velocity", []),
            "rpm":             h.get("rpm", []),
            "motor_temp_C":    h.get("pm_temp", []),
            "soc_pct":         h.get("soc", []),
            "remaining_km":    h.get("remaining_km", []),
            "torque_Nm":       h.get("torque", []),
            "throttle_pct":    h.get("throttle", []),
            "slope":           h.get("slope", []),
            "regen":           h.get("regen", []),
            "u_d":             h.get("u_d", []),
            "u_q":             h.get("u_q", []),
            "i_d":             h.get("i_d", []),
            "i_q":             h.get("i_q", []),
            "accel_ms2":       h.get("accel", []),
            "energy_norm":     h.get("energy_norm", []),
            "duty_cycle":      h.get("duty_cycle", []),
            "v_phase":         h.get("v_phase", []),
            "stator_temp_C":   h.get("stator_temp", []),
            "battery_temp_C":  h.get("battery_temp_display", []),
        })

        df_summary = pd.DataFrame([{
            "scenario":                 s.get("scenario_name", ""),
            "total_steps":              s.get("total_steps", 0),
            "duration_s":               s.get("duration_s", 0),
            "total_distance_km":        s.get("total_distance_km", 0),
            "avg_speed_kmh":            s.get("avg_speed_kmh", 0),
            "starting_soc_pct":         s.get("soc_init", 80),
            "final_soc_pct":            s.get("soc_final", 0),
            "soc_consumed_pct":         s.get("soc_consumed_pct", 0),
            "energy_consumed_wh":       s.get("energy_consumed_wh", 0),
            "regen_recovered_wh":       s.get("regen_recovered_wh", 0),
            "net_energy_wh":            s.get("net_energy_wh", 0),
            "regen_recovery_pct":       round(regen_pct, 2),
            "avg_efficiency_wh_per_km": s.get("avg_efficiency_wh_km", 0),
            "peak_rotor_temp_C":        s.get("peak_rotor_temp", 0),
            "time_above_warn_80C_s":    s.get("time_above_warn_s", 0),
            "time_above_critical_s":    s.get("time_critical_s", 0),
            "final_range_km":           s.get("final_range_km", 0),
        }])

        safe_name = scenario_name.replace(" ", "_").lower()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{safe_name}_simulation_data.csv",
                        df_sim.to_csv(index=False).encode("utf-8"))
            zf.writestr(f"{safe_name}_summary_metrics.csv",
                        df_summary.to_csv(index=False).encode("utf-8"))

        zip_buffer.seek(0)
        ec1, ec2, ec3 = st.columns([1, 2, 1])
        with ec2:
            st.download_button(
                label="⬇  Download All Results (ZIP)",
                data=zip_buffer.read(),
                file_name=f"{safe_name}_digital_shadow_results.zip",
                mime="application/zip",
                use_container_width=True,
                type="primary",
            )

        # Full trip graphs
        st.markdown('<p class="section-hdr">Full Trip Graphs</p>', unsafe_allow_html=True)
        st.plotly_chart(make_speed_throttle_regen_chart(full_history),
                        use_container_width=True, key="fs_g1")
        st.plotly_chart(make_battery_consumption_chart(full_history),
                        use_container_width=True, key="fs_g2")
        st.plotly_chart(make_regen_detail_chart(full_history),
                        use_container_width=True, key="fs_g3")
        st.plotly_chart(make_range_estimation_chart(full_history),
                        use_container_width=True, key="fs_g4")

# ─────────────────────────────────────────────
#  AUTO-REFRESH every 1 second
#  Only refresh while simulation is running
# ─────────────────────────────────────────────
if not sim_complete:
    time.sleep(1.0)
    st.rerun()
