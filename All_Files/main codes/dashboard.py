"""
E-Scooter Digital Twin Dashboard
==================================
Streamlit dashboard connecting all 4 trained ML models
in a real-time feedback loop simulation.

Run:
    pip install streamlit plotly
    streamlit run dashboard.py

Models required in Models/ folder:
    controller_model.joblib      controller_scaler.joblib
    motor_model.keras            motor_feat_scaler.joblib
    motor_tgt_scaler.joblib      motor_config.joblib
    dynamics_model.joblib        dynamics_scaler.joblib
    range_model.joblib           range_scaler.joblib
    range_config.joblib
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="E-Scooter Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Rajdhani:wght@400;500;600;700&display=swap');

    :root {
        --bg-primary: #0a0e1a;
        --bg-secondary: #111827;
        --bg-card: #1a2235;
        --accent-cyan: #00d4ff;
        --accent-green: #00ff88;
        --accent-orange: #ff6b35;
        --accent-red: #ff3366;
        --accent-yellow: #ffd700;
        --text-primary: #e8f0fe;
        --text-secondary: #8899aa;
        --border: #2a3a4a;
    }

    .stApp {
        background: var(--bg-primary);
        font-family: 'Rajdhani', sans-serif;
    }

    .main .block-container {
        padding: 1rem 2rem;
        max-width: 100%;
    }

    /* Header */
    .dt-header {
        background: linear-gradient(135deg, #0a0e1a 0%, #1a2235 50%, #0a0e1a 100%);
        border: 1px solid var(--accent-cyan);
        border-radius: 12px;
        padding: 20px 30px;
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
    }
    .dt-header::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-cyan), var(--accent-green), transparent);
    }
    .dt-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: var(--accent-cyan);
        letter-spacing: 3px;
        text-transform: uppercase;
        margin: 0;
    }
    .dt-subtitle {
        color: var(--text-secondary);
        font-size: 0.9rem;
        letter-spacing: 2px;
        margin: 4px 0 0 0;
    }
    .dt-status {
        display: inline-block;
        background: rgba(0, 255, 136, 0.1);
        border: 1px solid var(--accent-green);
        color: var(--accent-green);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        letter-spacing: 1px;
    }

    /* Metric Cards */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 16px 20px;
        position: relative;
        overflow: hidden;
        transition: border-color 0.3s;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: var(--accent-cyan);
    }
    .metric-card.warning::before { background: var(--accent-orange); }
    .metric-card.danger::before  { background: var(--accent-red); }
    .metric-card.good::before    { background: var(--accent-green); }

    .metric-label {
        font-size: 0.7rem;
        letter-spacing: 2px;
        color: var(--text-secondary);
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1;
    }
    .metric-unit {
        font-size: 0.8rem;
        color: var(--text-secondary);
        margin-left: 4px;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: var(--text-secondary);
        margin-top: 4px;
    }

    /* Section Headers */
    .section-header {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.75rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: var(--accent-cyan);
        border-bottom: 1px solid var(--border);
        padding-bottom: 6px;
        margin: 16px 0 12px 0;
    }

    /* Alert Banners */
    .alert-banner {
        background: rgba(255, 51, 102, 0.1);
        border: 1px solid var(--accent-red);
        border-radius: 8px;
        padding: 10px 16px;
        color: var(--accent-red);
        font-size: 0.85rem;
        letter-spacing: 1px;
        margin: 4px 0;
    }
    .warn-banner {
        background: rgba(255, 107, 53, 0.1);
        border: 1px solid var(--accent-orange);
        border-radius: 8px;
        padding: 10px 16px;
        color: var(--accent-orange);
        font-size: 0.85rem;
        letter-spacing: 1px;
        margin: 4px 0;
    }
    .ok-banner {
        background: rgba(0, 255, 136, 0.05);
        border: 1px solid var(--accent-green);
        border-radius: 8px;
        padding: 10px 16px;
        color: var(--accent-green);
        font-size: 0.85rem;
        letter-spacing: 1px;
        margin: 4px 0;
    }

    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
    }

    /* Plotly chart background fix */
    .js-plotly-plot .plotly .svg-container {
        border-radius: 8px;
    }

    /* Step counter */
    .step-badge {
        background: var(--bg-card);
        border: 1px solid var(--accent-cyan);
        border-radius: 8px;
        padding: 8px 16px;
        font-family: 'JetBrains Mono', monospace;
        color: var(--accent-cyan);
        font-size: 0.9rem;
        display: inline-block;
    }

    /* Flow diagram */
    .flow-box {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 10px;
        text-align: center;
        font-size: 0.75rem;
        letter-spacing: 1px;
        color: var(--text-secondary);
    }
    .flow-box.active {
        border-color: var(--accent-cyan);
        color: var(--accent-cyan);
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
MODEL_DIR          = "Models"
SCOOTER_MASS       = 90.0
SCOOTER_BATTERY_WH = 446.0
HISTORY_LEN        = 200   # steps to keep in live charts

# Motor thermal thresholds (°C)
TEMP_WARN     = 80.0
TEMP_CRITICAL = 100.0
SOC_WARN      = 25.0
SOC_CRITICAL  = 10.0

# ─────────────────────────────────────────────
#  LOAD MODELS (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    try:
        ctrl_model  = joblib.load(os.path.join(MODEL_DIR, "controller_model.joblib"))
        ctrl_scaler = joblib.load(os.path.join(MODEL_DIR, "controller_scaler.joblib"))

        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        motor_model   = tf.keras.models.load_model(os.path.join(MODEL_DIR, "motor_model.keras"))
        motor_feat_sc = joblib.load(os.path.join(MODEL_DIR, "motor_feat_scaler.joblib"))
        motor_tgt_sc  = joblib.load(os.path.join(MODEL_DIR, "motor_tgt_scaler.joblib"))
        motor_config  = joblib.load(os.path.join(MODEL_DIR, "motor_config.joblib"))

        dyn_model   = joblib.load(os.path.join(MODEL_DIR, "dynamics_model.joblib"))
        dyn_scaler  = joblib.load(os.path.join(MODEL_DIR, "dynamics_scaler.joblib"))

        rng_model   = joblib.load(os.path.join(MODEL_DIR, "range_model.joblib"))
        rng_scaler  = joblib.load(os.path.join(MODEL_DIR, "range_scaler.joblib"))
        rng_config  = joblib.load(os.path.join(MODEL_DIR, "range_config.joblib"))

        return {
            'ctrl_model'   : ctrl_model,
            'ctrl_scaler'  : ctrl_scaler,
            'motor_model'  : motor_model,
            'motor_feat_sc': motor_feat_sc,
            'motor_tgt_sc' : motor_tgt_sc,
            'motor_config' : motor_config,
            'dyn_model'    : dyn_model,
            'dyn_scaler'   : dyn_scaler,
            'rng_model'    : rng_model,
            'rng_scaler'   : rng_scaler,
            'rng_config'   : rng_config,
        }, None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────
#  DIGITAL TWIN PREDICTION STEP
# ─────────────────────────────────────────────
def run_dt_step(models, state, throttle, slope, ambient, trip_type, regen):
    """
    Run one complete Digital Twin timestep through all 4 models.
    Returns updated state dictionary.
    """
    s = state.copy()

    # ── Step 1: Motor Controller ──
    ctrl_input = np.array([[
        s['throttle_proxy'],
        s['i_d_prev'],
        s['i_q_prev'],
        s['motor_speed_prev'],
        s['pm_prev'],
        s['stator_winding_prev'],
        ambient,
        s['duty_cycle_prev'],
    ]])
    ctrl_sc   = models['ctrl_scaler'].transform(ctrl_input)
    ctrl_pred = models['ctrl_model'].predict(ctrl_sc)
    u_d, u_q  = float(ctrl_pred[0, 0]), float(ctrl_pred[0, 1])

    # ── Step 2: Motor Performance (LSTM) ──
    # Build input row for this timestep
    motor_row = np.array([[
        u_d, u_q,
        s['i_d_prev'], s['i_q_prev'],
        s['motor_speed_prev'],
        s['motor_speed_prev'] * (2 * np.pi / 60),
        s['pm_prev'], s['stator_winding_prev'],
        s['stator_tooth_prev'], s['stator_yoke_prev'],
        ambient, s['t_load'],
    ]])
    motor_row_sc = models['motor_feat_sc'].transform(motor_row)

    # Update rolling sequence buffer
    seq = s['motor_seq_buffer'].copy()
    seq = np.roll(seq, -1, axis=0)
    seq[-1] = motor_row_sc[0]
    s['motor_seq_buffer'] = seq

    # Predict
    seq_input  = seq[np.newaxis, :, :]
    motor_pred_sc = models['motor_model'].predict(seq_input, verbose=0)
    motor_pred    = models['motor_tgt_sc'].inverse_transform(motor_pred_sc)[0]

    i_d      = float(motor_pred[0])
    i_q      = float(motor_pred[1])
    torque   = float(motor_pred[2])
    rpm      = float(motor_pred[3])
    pm_temp  = float(motor_pred[4])
    stator_t = float(motor_pred[5])

    # ── Step 3: Vehicle Dynamics ──
    dyn_input = np.array([[
        throttle,
        s['velocity_prev'],
        s['velocity_prev'] / 3.6,
        s['accel_prev'],
        s['torque_prev'],
        slope, regen, ambient, trip_type
    ]])
    dyn_sc   = models['dyn_scaler'].transform(dyn_input)
    dyn_pred = models['dyn_model'].predict(dyn_sc)[0]
    velocity = float(np.clip(dyn_pred[0], 0, 150))
    accel    = float(dyn_pred[1])
    dyn_torq = float(dyn_pred[2])

    # ── Step 4: Range Management ──
    rng_input = np.array([[
        throttle, velocity, accel, dyn_torq,
        slope, regen,
        s['battery_temp'], ambient,
        s['soc_prev'],
        s['energy_norm_prev'],
        s['velocity_prev'], trip_type
    ]])
    rng_sc   = models['rng_scaler'].transform(rng_input)
    rng_pred = models['rng_model'].predict(rng_sc)[0]
    soc      = float(np.clip(rng_pred[0], 0, 100))
    energy_n = float(rng_pred[2])

    # ── Compute derived values ──
    scooter_energy_wh = abs(energy_n) * SCOOTER_MASS
    steps_per_km      = 1000 / max(velocity / 3.6 * 0.1, 0.001)
    energy_per_km     = scooter_energy_wh * steps_per_km
    remaining_km      = (soc / 100.0 * SCOOTER_BATTERY_WH) / max(energy_per_km, 0.1)
    remaining_km      = float(np.clip(remaining_km, 0, 100))

    v_phase = float(np.sqrt(u_d**2 + u_q**2))
    duty    = float(np.clip(v_phase / 48.0, 0, 1))
    iq_max  = 250.0
    throttle_proxy = float((i_q / iq_max) * 100)
    t_load  = float(torque - 0.0011 * (rpm * 2 * np.pi / 60) / 0.5 - 0.0015 * (rpm * 2 * np.pi / 60))

    # ── Build updated state ──
    new_state = {
        # Controller state
        'throttle_proxy'     : throttle_proxy,
        'i_d_prev'           : i_d,
        'i_q_prev'           : i_q,
        'motor_speed_prev'   : rpm,
        'pm_prev'            : pm_temp,
        'stator_winding_prev': stator_t,
        'duty_cycle_prev'    : duty,
        'stator_tooth_prev'  : s['stator_tooth_prev'],
        'stator_yoke_prev'   : s['stator_yoke_prev'],
        't_load'             : t_load,
        # Dynamics state
        'velocity_prev'      : velocity,
        'accel_prev'         : accel,
        'torque_prev'        : dyn_torq,
        # Range state
        'soc_prev'           : soc,
        'energy_norm_prev'   : energy_n,
        'battery_temp'       : s['battery_temp'],
        # LSTM buffer
        'motor_seq_buffer'   : s['motor_seq_buffer'],
        # Outputs for display
        'u_d': u_d, 'u_q': u_q,
        'i_d': i_d, 'i_q': i_q,
        'torque': torque, 'rpm': rpm,
        'pm_temp': pm_temp, 'stator_temp': stator_t,
        'velocity': velocity, 'accel': accel,
        'soc': soc, 'energy_norm': energy_n,
        'remaining_km': remaining_km,
        'duty_cycle': duty,
        'v_phase': v_phase,
    }
    return new_state

# ─────────────────────────────────────────────
#  INITIALISE SESSION STATE
# ─────────────────────────────────────────────
def init_state(models, ambient, soc_start):
    SEQ_LEN = models['motor_config']['seq_len']
    return {
        # Controller
        'throttle_proxy'     : 0.0,
        'i_d_prev'           : 0.0,
        'i_q_prev'           : 0.0,
        'motor_speed_prev'   : 0.0,
        'pm_prev'            : ambient,
        'stator_winding_prev': ambient,
        'stator_tooth_prev'  : ambient,
        'stator_yoke_prev'   : ambient,
        'duty_cycle_prev'    : 0.0,
        't_load'             : 0.0,
        # Dynamics
        'velocity_prev'      : 0.0,
        'accel_prev'         : 0.0,
        'torque_prev'        : 0.0,
        # Range
        'soc_prev'           : soc_start,
        'energy_norm_prev'   : 0.0,
        'battery_temp'       : ambient,
        # LSTM buffer — zeros
        'motor_seq_buffer'   : np.zeros((SEQ_LEN, 12), dtype=np.float32),
        # Outputs
        'u_d': 0.0, 'u_q': 0.0,
        'i_d': 0.0, 'i_q': 0.0,
        'torque': 0.0, 'rpm': 0.0,
        'pm_temp': ambient, 'stator_temp': ambient,
        'velocity': 0.0, 'accel': 0.0,
        'soc': soc_start, 'energy_norm': 0.0,
        'remaining_km': (soc_start / 100.0 * SCOOTER_BATTERY_WH) / 16.6,
        'duty_cycle': 0.0,
        'v_phase': 0.0,
    }

def init_history():
    return {k: [] for k in [
        'step', 'throttle', 'u_d', 'u_q', 'v_phase', 'duty_cycle',
        'i_d', 'i_q', 'torque', 'rpm', 'pm_temp', 'stator_temp',
        'velocity', 'accel', 'soc', 'remaining_km', 'energy_norm',
    ]}

def append_history(history, step, throttle, state):
    history['step'].append(step)
    history['throttle'].append(throttle)
    for k in ['u_d', 'u_q', 'v_phase', 'duty_cycle',
              'i_d', 'i_q', 'torque', 'rpm', 'pm_temp', 'stator_temp',
              'velocity', 'accel', 'soc', 'remaining_km', 'energy_norm']:
        history[k].append(state.get(k, 0.0))
    # Trim to last HISTORY_LEN points
    if len(history['step']) > HISTORY_LEN:
        for k in history:
            history[k] = history[k][-HISTORY_LEN:]
    return history

# ─────────────────────────────────────────────
#  STOCHASTIC TRIP GENERATOR
# ─────────────────────────────────────────────
def generate_stochastic_trip(scenario, total_steps=5000):
    """Generates dynamic inputs using Base Intent + Gaussian Random Walks."""
    t = np.arange(total_steps)
    throttle = np.zeros(total_steps)
    
    # 1. Base Driver Intent
    if scenario == "Urban Commute (Stop & Go)":
        base_throttle = (np.sin(t / 40) > 0) * 50.0 
    elif scenario == "Highway Cruise":
        base_throttle = np.full(total_steps, 70.0)
        base_throttle[:100] = np.linspace(0, 70, 100)
    elif scenario == "Aggressive Rider":
        base_throttle = (np.sin(t / 20) > 0) * 90.0
    else: 
        base_throttle = np.full(total_steps, 40.0)

    # 2. Box-Muller Noise (Autoregressive random walk)
    raw_gaussian = np.random.normal(0, 1, total_steps)
    noise = np.zeros(total_steps)
    for i in range(1, total_steps):
        noise[i] = (noise[i-1] * 0.95) + (raw_gaussian[i] * 15.0 * 0.1)

    throttle = np.clip(base_throttle + noise, 0, 100)

    # 3. Dynamic Road Slope
    slope_gaussian = np.random.normal(0, 1, total_steps)
    slope_noise = np.zeros(total_steps)
    for i in range(1, total_steps):
        slope_noise[i] = slope_noise[i-1] + (slope_gaussian[i] * 0.002)
    slope = np.clip(slope_noise, -0.15, 0.15)
    
    # 4. Regenerative Braking (auto-apply when throttle drops)
    regen = np.where(throttle < 1.0, 0.5, 0.0)

    return throttle, slope, regen

# ─────────────────────────────────────────────
#  GAUGE CHART
# ─────────────────────────────────────────────
def make_gauge(value, title, min_val, max_val, unit,
               warn=None, critical=None, color='#00d4ff'):
    if critical and value >= critical:
        bar_color = '#ff3366'
    elif warn and value >= warn:
        bar_color = '#ff6b35'
    else:
        bar_color = color

    steps = [{'range': [min_val, max_val], 'color': '#1a2235'}]
    threshold = None

    if warn:
        steps = [
            {'range': [min_val, warn],     'color': '#1a2235'},
            {'range': [warn, critical or max_val], 'color': '#2a1a1a'},
        ]
        if critical:
            steps.append({'range': [critical, max_val], 'color': '#3a0a0a'})
        threshold = {'line': {'color': '#ff3366', 'width': 2},
                     'thickness': 0.75,
                     'value': critical or warn}

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': f' {unit}', 'font': {'size': 18,
                'color': '#e8f0fe', 'family': 'JetBrains Mono'}},
        title={'text': title,
               'font': {'size': 11, 'color': '#8899aa',
                        'family': 'Rajdhani'}},
        gauge={
            'axis': {'range': [min_val, max_val],
                     'tickcolor': '#8899aa',
                     'tickfont': {'size': 9, 'color': '#8899aa'},
                     'nticks': 5},
            'bar': {'color': bar_color, 'thickness': 0.25},
            'bgcolor': 'rgba(0,0,0,0)',
            'bordercolor': '#2a3a4a',
            'steps': steps,
            'threshold': threshold,
        }
    ))
    fig.update_layout(
        height=180,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e8f0fe',
    )
    return fig

# ─────────────────────────────────────────────
#  LINE CHART
# ─────────────────────────────────────────────
def make_line(history, key, title, unit, color='#00d4ff',
              warn_line=None, crit_line=None):
    fig = go.Figure()
    x   = history['step']
    y   = history[key]

    # Fill area
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color=color, width=2),
        fill='tozeroy',
        fillcolor=color.replace(')', ', 0.08)').replace('rgb', 'rgba')
                  if 'rgb' in color else color + '14',
        name=title
    ))

    if warn_line:
        fig.add_hline(y=warn_line, line_dash='dash',
                      line_color='#ff6b35', line_width=1,
                      annotation_text='WARN',
                      annotation_font_color='#ff6b35',
                      annotation_font_size=9)
    if crit_line:
        fig.add_hline(y=crit_line, line_dash='dash',
                      line_color='#ff3366', line_width=1,
                      annotation_text='CRIT',
                      annotation_font_color='#ff3366',
                      annotation_font_size=9)

    fig.update_layout(
        height=160,
        margin=dict(l=40, r=10, t=25, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        title=dict(text=f'{title} ({unit})', font=dict(
            size=10, color='#8899aa', family='Rajdhani')),
        xaxis=dict(showgrid=False, color='#8899aa',
                   tickfont=dict(size=8), title='Step'),
        yaxis=dict(showgrid=True, gridcolor='#1a2235',
                   color='#8899aa', tickfont=dict(size=8)),
    )
    return fig

# ─────────────────────────────────────────────
#  SOC BAR
# ─────────────────────────────────────────────
def make_soc_bar(soc):
    color = '#ff3366' if soc < SOC_CRITICAL else \
            '#ff6b35' if soc < SOC_WARN else \
            '#00d4ff' if soc < 60 else '#00ff88'
    fig = go.Figure(go.Bar(
        x=[soc], y=['SoC'],
        orientation='h',
        marker_color=color,
        marker_line_width=0,
        text=[f'{soc:.1f}%'],
        textposition='inside',
        textfont=dict(size=14, color='white', family='JetBrains Mono'),
    ))
    fig.add_trace(go.Bar(
        x=[100 - soc], y=['SoC'],
        orientation='h',
        marker_color='#1a2235',
        marker_line_width=0,
        showlegend=False,
    ))
    fig.update_layout(
        height=60, barmode='stack',
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
    )
    return fig

# ─────────────────────────────────────────────
#  METRIC CARD HTML
# ─────────────────────────────────────────────
def metric_card(label, value, unit, sub='', status='normal'):
    cls = {'normal': '', 'warning': 'warning', 'danger': 'danger', 'good': 'good'}
    return f"""
    <div class="metric-card {cls.get(status, '')}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}<span class="metric-unit">{unit}</span></div>
        <div class="metric-sub">{sub}</div>
    </div>"""

# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────

# Load models
models, load_error = load_all_models()

# ── Header ──
st.markdown("""
<div class="dt-header">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <div>
            <p class="dt-title">⚡ E-Scooter Digital Twin</p>
            <p class="dt-subtitle">DATA-DRIVEN VIRTUAL SIMULATION PLATFORM</p>
        </div>
        <div style="text-align:right;">
            <span class="dt-status">● SYSTEM ONLINE</span>
            <p style="color:#8899aa; font-size:0.75rem; margin:4px 0 0 0; letter-spacing:1px;">
                4 ML MODELS ACTIVE
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.error(f"Failed to load models: {load_error}")
    st.info("Make sure all model files are in the Models/ folder and run from the project root directory.")
    st.stop()

# ── Sidebar Controls ──
with st.sidebar:
    st.markdown("""
    <p style="font-family:Rajdhani; font-size:1.1rem; color:#00d4ff;
              letter-spacing:2px; text-transform:uppercase;
              border-bottom:1px solid #2a3a4a; padding-bottom:8px;">
    ⚙ Control Panel
    </p>""", unsafe_allow_html=True)

    st.markdown("**Control Mode**")
    input_mode = st.radio("Select Input Mode", ["Manual Slider", "Stochastic Simulation"], horizontal=True, label_visibility="collapsed")

    if input_mode == "Manual Slider":
        st.markdown("**Rider Input**")
        throttle = st.slider("Throttle (%)", 0, 100, 40, 1)
        regen    = st.slider("Regen Braking", 0.0, 1.0, 0.0, 0.1)
        
        st.markdown("**Road Conditions**")
        slope     = st.slider("Slope (rise/run)", -0.20, 0.20, 0.00, 0.01, format="%.2f")
    else:
        st.markdown("**Stochastic Simulation Engine**")
        scenario = st.selectbox("Driving Profile", [
            "Urban Commute (Stop & Go)",
            "Highway Cruise",
            "Aggressive Rider",
            "Random Wander"
        ])
        
        # Generate the arrays once when the scenario changes
        if 'current_scenario' not in st.session_state or st.session_state.current_scenario != scenario:
            st.session_state.throttle_arr, st.session_state.slope_arr, st.session_state.regen_arr = generate_stochastic_trip(scenario)
            st.session_state.current_scenario = scenario
        
        # Fetch dynamic values for the current timestep
        idx = st.session_state.get('dt_step', 0) % len(st.session_state.throttle_arr)
        throttle = float(st.session_state.throttle_arr[idx])
        slope = float(st.session_state.slope_arr[idx])
        regen = float(st.session_state.regen_arr[idx])
        
        st.markdown(f"""
        <div style='background:var(--bg-card); padding:10px; border-radius:8px; border:1px solid var(--border);'>
            <div style='font-size:0.8rem; color:#8899aa;'>Live Throttle: <span style='color:#00d4ff; font-weight:bold; font-size:1.1rem;'>{throttle:.1f}%</span></div>
            <div style='font-size:0.8rem; color:#8899aa;'>Live Slope: <span style='color:#ffd700; font-weight:bold;'>{slope*100:+.1f}%</span></div>
            <div style='font-size:0.8rem; color:#8899aa;'>Auto-Regen: <span style='color:#00ff88; font-weight:bold;'>{regen*100:.0f}%</span></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
    trip_type = st.selectbox("Season", ["Summer (TripA)", "Winter (TripB)"])
    trip_type_val = 0 if "Summer" in trip_type else 1

    st.markdown("**Environment**")
    ambient   = st.slider("Ambient Temp (°C)", -10, 45, 25, 1)
    soc_init  = st.slider("Starting SoC (%)", 10, 100, 80, 1)

    st.markdown("---")
    st.markdown("**Simulation Control**")
    run_mode  = st.selectbox("Mode", ["Manual Step", "Auto Run"])
    if run_mode == "Auto Run":
        speed = st.select_slider("Speed", ["Slow", "Normal", "Fast"],
                                  value="Normal")
        delay_map = {"Slow": 1.0, "Normal": 0.3, "Fast": 0.05}
        run_delay = delay_map[speed]
    else:
        run_delay = 0.0

    st.markdown("---")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        reset = st.button("↺ Reset", use_container_width=True)
    with col_r2:
        step_btn = st.button("▶ Step", use_container_width=True,
                             disabled=(run_mode == "Auto Run"))

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.7rem; color:#8899aa; letter-spacing:1px;">
    <p style="margin:2px 0;">CONTROLLER  XGBoost</p>
    <p style="margin:2px 0;">MOTOR       LSTM (50 seq)</p>
    <p style="margin:2px 0;">DYNAMICS    XGBoost</p>
    <p style="margin:2px 0;">RANGE       XGBoost</p>
    </div>""", unsafe_allow_html=True)

# ── Initialise / Reset session ──
if reset or 'dt_state' not in st.session_state:
    st.session_state.dt_state   = init_state(models, ambient, soc_init)
    st.session_state.dt_history = init_history()
    st.session_state.dt_step    = 0
    st.session_state.running    = False
    st.session_state.alerts     = []

state   = st.session_state.dt_state
history = st.session_state.dt_history

# ── Auto Run ──
if run_mode == "Auto Run":
    st.session_state.running = True

# ── Step execution ──
def execute_step():
    s = run_dt_step(
        models, st.session_state.dt_state,
        throttle, slope, ambient, trip_type_val, regen
    )
    st.session_state.dt_state   = s
    st.session_state.dt_history = append_history(
        st.session_state.dt_history,
        st.session_state.dt_step, throttle, s
    )
    st.session_state.dt_step += 1

    # Generate alerts
    alerts = []
    if s['pm_temp'] >= TEMP_CRITICAL:
        alerts.append(('danger',
            f"⚠ CRITICAL: Rotor temperature {s['pm_temp']:.1f}°C — "
            f"reduce throttle immediately"))
    elif s['pm_temp'] >= TEMP_WARN:
        alerts.append(('warning',
            f"△ WARNING: Rotor temperature {s['pm_temp']:.1f}°C — "
            f"approaching thermal limit"))
    if s['stator_temp'] >= TEMP_CRITICAL:
        alerts.append(('danger',
            f"⚠ CRITICAL: Stator temperature {s['stator_temp']:.1f}°C"))
    elif s['stator_temp'] >= TEMP_WARN:
        alerts.append(('warning',
            f"△ WARNING: Stator temperature {s['stator_temp']:.1f}°C"))
    if s['soc'] <= SOC_CRITICAL:
        alerts.append(('danger',
            f"⚠ CRITICAL: Battery {s['soc']:.1f}% — "
            f"{s['remaining_km']:.1f} km remaining"))
    elif s['soc'] <= SOC_WARN:
        alerts.append(('warning',
            f"△ LOW BATTERY: {s['soc']:.1f}% — "
            f"{s['remaining_km']:.1f} km remaining"))
    if not alerts:
        alerts.append(('ok', "✓ All systems nominal"))
    st.session_state.alerts = alerts

if (run_mode == "Manual Step" and step_btn) or run_mode == "Auto Run":
    execute_step()
    state   = st.session_state.dt_state
    history = st.session_state.dt_history

# ── Step counter ──
col_sc1, col_sc2, col_sc3 = st.columns([1, 2, 1])
with col_sc2:
    st.markdown(f"""
    <div style="text-align:center; margin-bottom:8px;">
        <span class="step-badge">
            STEP {st.session_state.dt_step:05d} &nbsp;|&nbsp;
            T = {st.session_state.dt_step * 0.1:.1f}s
        </span>
    </div>""", unsafe_allow_html=True)

# ── Alerts ──
for alert_type, msg in st.session_state.get('alerts', []):
    if alert_type == 'danger':
        st.markdown(f'<div class="alert-banner">{msg}</div>',
                    unsafe_allow_html=True)
    elif alert_type == 'warning':
        st.markdown(f'<div class="warn-banner">{msg}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ok-banner">{msg}</div>',
                    unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  MAIN DASHBOARD LAYOUT
# ══════════════════════════════════════════════

# ── Row 1: Key Metrics ──
st.markdown('<p class="section-header">LIVE METRICS</p>',
            unsafe_allow_html=True)

c1, c2, c3, c4, c5, c6 = st.columns(6)

pm_status = ('danger'  if state['pm_temp'] >= TEMP_CRITICAL else
             'warning' if state['pm_temp'] >= TEMP_WARN else 'normal')
soc_status = ('danger'  if state['soc'] <= SOC_CRITICAL else
              'warning' if state['soc'] <= SOC_WARN else 'good')

with c1:
    st.markdown(metric_card("VEHICLE SPEED", f"{state['velocity']:.1f}",
                "km/h", f"Accel: {state['accel']:+.2f} m/s²"),
                unsafe_allow_html=True)
with c2:
    st.markdown(metric_card("MOTOR RPM", f"{state['rpm']:.0f}",
                "RPM", f"Torque: {state['torque']:.1f} Nm"),
                unsafe_allow_html=True)
with c3:
    st.markdown(metric_card("ROTOR TEMP", f"{state['pm_temp']:.1f}",
                "°C", f"Stator: {state['stator_temp']:.1f}°C",
                status=pm_status),
                unsafe_allow_html=True)
with c4:
    st.markdown(metric_card("BATTERY SoC", f"{state['soc']:.1f}",
                "%", f"Range: {state['remaining_km']:.1f} km",
                status=soc_status),
                unsafe_allow_html=True)
with c5:
    st.markdown(metric_card("PHASE VOLTAGE", f"{state['v_phase']:.1f}",
                "V", f"u_d:{state['u_d']:.1f} u_q:{state['u_q']:.1f}"),
                unsafe_allow_html=True)
with c6:
    st.markdown(metric_card("DUTY CYCLE", f"{state['duty_cycle']*100:.1f}",
                "%", f"I_q: {state['i_q']:.1f} A"),
                unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 2: Gauges ──
st.markdown('<p class="section-header">GAUGES</p>',
            unsafe_allow_html=True)

g1, g2, g3, g4, g5 = st.columns(5)

with g1:
    st.plotly_chart(
        make_gauge(state['velocity'], "SPEED", 0, 80, "km/h"),
        use_container_width=True, key="g_spd")
with g2:
    st.plotly_chart(
        make_gauge(state['rpm'], "MOTOR RPM", 0, 6000, "RPM"),
        use_container_width=True, key="g_rpm")
with g3:
    st.plotly_chart(
        make_gauge(state['pm_temp'], "ROTOR TEMP", 0, 130, "°C",
                   warn=TEMP_WARN, critical=TEMP_CRITICAL,
                   color='#ff6b35'),
        use_container_width=True, key="g_tmp")
with g4:
    st.plotly_chart(
        make_gauge(state['soc'], "BATTERY SoC", 0, 100, "%",
                   warn=SOC_WARN, critical=SOC_CRITICAL,
                   color='#00ff88'),
        use_container_width=True, key="g_soc")
with g5:
    st.plotly_chart(
        make_gauge(abs(state['torque']), "TORQUE", 0, 250, "Nm",
                   color='#ffd700'),
        use_container_width=True, key="g_trq")

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 3: SoC Bar + Range ──
st.markdown('<p class="section-header">BATTERY & RANGE</p>',
            unsafe_allow_html=True)

rb1, rb2, rb3 = st.columns([3, 1, 1])
with rb1:
    st.plotly_chart(make_soc_bar(state['soc']),
                    use_container_width=True, key="soc_bar")
with rb2:
    st.markdown(metric_card("REMAINING RANGE",
                f"{state['remaining_km']:.1f}", "km",
                f"At {state['velocity']:.0f} km/h"),
                unsafe_allow_html=True)
with rb3:
    energy_wh_km = abs(state['energy_norm']) * SCOOTER_MASS / max(
        state['velocity'] / 3.6 * 0.1 * 10, 0.001)
    st.markdown(metric_card("ENERGY RATE",
                f"{energy_wh_km:.1f}", "Wh/km",
                f"Scooter normalised"),
                unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 4: History Charts — Motor Subsystem ──
if len(history['step']) > 2:
    st.markdown('<p class="section-header">MOTOR SUBSYSTEM — HISTORY</p>',
                unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.plotly_chart(make_line(history, 'rpm', 'Motor RPM', 'RPM',
                                   color='#00d4ff'),
                        use_container_width=True, key="h_rpm")
    with mc2:
        st.plotly_chart(make_line(history, 'torque', 'Torque', 'Nm',
                                   color='#ffd700'),
                        use_container_width=True, key="h_trq")
    with mc3:
        st.plotly_chart(make_line(history, 'pm_temp', 'Rotor Temp', '°C',
                                   color='#ff6b35',
                                   warn_line=TEMP_WARN,
                                   crit_line=TEMP_CRITICAL),
                        use_container_width=True, key="h_tmp")
    with mc4:
        st.plotly_chart(make_line(history, 'stator_temp', 'Stator Temp', '°C',
                                   color='#ff9955',
                                   warn_line=TEMP_WARN),
                        use_container_width=True, key="h_stmp")

    # ── Row 5: Controller Subsystem ──
    st.markdown('<p class="section-header">CONTROLLER SUBSYSTEM — HISTORY</p>',
                unsafe_allow_html=True)

    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        st.plotly_chart(make_line(history, 'u_d', 'u_d Voltage', 'V',
                                   color='#aa88ff'),
                        use_container_width=True, key="h_ud")
    with cc2:
        st.plotly_chart(make_line(history, 'u_q', 'u_q Voltage', 'V',
                                   color='#88aaff'),
                        use_container_width=True, key="h_uq")
    with cc3:
        st.plotly_chart(make_line(history, 'i_q', 'i_q Current', 'A',
                                   color='#ff88aa'),
                        use_container_width=True, key="h_iq")
    with cc4:
        st.plotly_chart(make_line(history, 'duty_cycle', 'Duty Cycle', '',
                                   color='#88ffaa'),
                        use_container_width=True, key="h_dc")

    # ── Row 6: Vehicle + Range ──
    st.markdown('<p class="section-header">VEHICLE DYNAMICS & RANGE — HISTORY</p>',
                unsafe_allow_html=True)

    vc1, vc2, vc3, vc4 = st.columns(4)
    with vc1:
        st.plotly_chart(make_line(history, 'velocity', 'Speed', 'km/h',
                                   color='#00ff88'),
                        use_container_width=True, key="h_vel")
    with vc2:
        st.plotly_chart(make_line(history, 'accel', 'Acceleration', 'm/s²',
                                   color='#ffdd00'),
                        use_container_width=True, key="h_acc")
    with vc3:
        st.plotly_chart(make_line(history, 'soc', 'Battery SoC', '%',
                                   color='#00d4ff',
                                   warn_line=SOC_WARN,
                                   crit_line=SOC_CRITICAL),
                        use_container_width=True, key="h_soc")
    with vc4:
        st.plotly_chart(make_line(history, 'remaining_km', 'Range Left', 'km',
                                   color='#44ddff'),
                        use_container_width=True, key="h_rng")

    # ── Row 7: Throttle input ──
    st.markdown('<p class="section-header">RIDER INPUT — HISTORY</p>',
                unsafe_allow_html=True)
    th1, th2 = st.columns([2, 2])
    with th1:
        st.plotly_chart(make_line(history, 'throttle', 'Throttle', '%',
                                   color='#ff6b35'),
                        use_container_width=True, key="h_thr")
    with th2:
        st.plotly_chart(make_line(history, 'v_phase', 'Phase Voltage', 'V',
                                   color='#bb99ff'),
                        use_container_width=True, key="h_vph")

# ── Digital Twin Flow Diagram ──
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<p class="section-header">DIGITAL TWIN FLOW</p>',
            unsafe_allow_html=True)

f1, fa1, f2, fa2, f3, fa3, f4 = st.columns([2, 0.3, 2, 0.3, 2, 0.3, 2])
with f1:
    st.markdown("""
    <div class="flow-box active">
        <div style="color:#00d4ff; font-size:0.9rem; font-weight:700;">CONTROLLER</div>
        <div style="color:#8899aa; font-size:0.7rem; margin-top:4px;">XGBoost</div>
        <div style="color:#e8f0fe; font-size:0.75rem; margin-top:6px;">
            throttle → u_d, u_q
        </div>
    </div>""", unsafe_allow_html=True)
with fa1:
    st.markdown('<div style="text-align:center; color:#00d4ff; font-size:1.5rem; margin-top:20px;">→</div>', unsafe_allow_html=True)
with f2:
    st.markdown("""
    <div class="flow-box active">
        <div style="color:#00d4ff; font-size:0.9rem; font-weight:700;">MOTOR</div>
        <div style="color:#8899aa; font-size:0.7rem; margin-top:4px;">LSTM (seq=50)</div>
        <div style="color:#e8f0fe; font-size:0.75rem; margin-top:6px;">
            u_d,u_q → i,τ,ω,T
        </div>
    </div>""", unsafe_allow_html=True)
with fa2:
    st.markdown('<div style="text-align:center; color:#00d4ff; font-size:1.5rem; margin-top:20px;">→</div>', unsafe_allow_html=True)
with f3:
    st.markdown("""
    <div class="flow-box active">
        <div style="color:#00d4ff; font-size:0.9rem; font-weight:700;">DYNAMICS</div>
        <div style="color:#8899aa; font-size:0.7rem; margin-top:4px;">XGBoost</div>
        <div style="color:#e8f0fe; font-size:0.75rem; margin-top:6px;">
            throttle,slope → v,a
        </div>
    </div>""", unsafe_allow_html=True)
with fa3:
    st.markdown('<div style="text-align:center; color:#00d4ff; font-size:1.5rem; margin-top:20px;">→</div>', unsafe_allow_html=True)
with f4:
    st.markdown("""
    <div class="flow-box active">
        <div style="color:#00d4ff; font-size:0.9rem; font-weight:700;">RANGE</div>
        <div style="color:#8899aa; font-size:0.7rem; margin-top:4px;">XGBoost</div>
        <div style="color:#e8f0fe; font-size:0.75rem; margin-top:6px;">
            v,τ,T → SoC, km
        </div>
    </div>""", unsafe_allow_html=True)

# ── Auto-rerun for Auto mode ──
if run_mode == "Auto Run" and state.get('soc', 0) > 0.5:
    time.sleep(run_delay)
    st.rerun()
elif run_mode == "Auto Run" and state.get('soc', 0) <= 0.5:
    st.markdown('<div class="alert-banner">⚠ BATTERY DEPLETED — Simulation ended. Press Reset to restart.</div>',
                unsafe_allow_html=True)
