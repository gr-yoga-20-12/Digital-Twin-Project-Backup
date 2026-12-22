"""
E-Scooter Digital Twin Dashboard — v2
========================================
Streamlit dashboard with two input modes:
  1. Manual Slider  — user controls inputs directly
  2. Stochastic Simulation — auto-generated realistic driving profiles

Run:
    pip install streamlit plotly
    streamlit run dashboard.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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

    .stApp { background: var(--bg-primary); font-family: 'Rajdhani', sans-serif; }
    .main .block-container { padding: 1rem 2rem; max-width: 100%; }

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
        font-size: 2rem; font-weight: 700;
        color: var(--accent-cyan);
        letter-spacing: 3px; text-transform: uppercase; margin: 0;
    }
    .dt-subtitle { color: var(--text-secondary); font-size: 0.9rem; letter-spacing: 2px; margin: 4px 0 0 0; }
    .dt-status {
        display: inline-block;
        background: rgba(0,255,136,0.1); border: 1px solid var(--accent-green);
        color: var(--accent-green); padding: 4px 12px; border-radius: 20px;
        font-size: 0.8rem; letter-spacing: 1px;
    }

    .metric-card {
        background: var(--bg-card); border: 1px solid var(--border);
        border-radius: 10px; padding: 16px 20px;
        position: relative; overflow: hidden;
    }
    .metric-card::before {
        content: ''; position: absolute; top: 0; left: 0;
        width: 3px; height: 100%; background: var(--accent-cyan);
    }
    .metric-card.warning::before { background: var(--accent-orange); }
    .metric-card.danger::before  { background: var(--accent-red); }
    .metric-card.good::before    { background: var(--accent-green); }

    .metric-label { font-size: 0.7rem; letter-spacing: 2px; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 6px; }
    .metric-value { font-family: 'JetBrains Mono', monospace; font-size: 1.8rem; font-weight: 700; color: var(--text-primary); line-height: 1; }
    .metric-unit  { font-size: 0.8rem; color: var(--text-secondary); margin-left: 4px; }
    .metric-sub   { font-size: 0.75rem; color: var(--text-secondary); margin-top: 4px; }

    .section-header {
        font-family: 'Rajdhani', sans-serif; font-size: 0.75rem;
        letter-spacing: 3px; text-transform: uppercase;
        color: var(--accent-cyan); border-bottom: 1px solid var(--border);
        padding-bottom: 6px; margin: 16px 0 12px 0;
    }

    .alert-banner { background: rgba(255,51,102,0.1); border: 1px solid var(--accent-red); border-radius: 8px; padding: 10px 16px; color: var(--accent-red); font-size: 0.85rem; letter-spacing: 1px; margin: 4px 0; }
    .warn-banner  { background: rgba(255,107,53,0.1); border: 1px solid var(--accent-orange); border-radius: 8px; padding: 10px 16px; color: var(--accent-orange); font-size: 0.85rem; letter-spacing: 1px; margin: 4px 0; }
    .ok-banner    { background: rgba(0,255,136,0.05); border: 1px solid var(--accent-green); border-radius: 8px; padding: 10px 16px; color: var(--accent-green); font-size: 0.85rem; letter-spacing: 1px; margin: 4px 0; }

    .live-input-box {
        background: var(--bg-card); padding: 12px 16px;
        border-radius: 8px; border: 1px solid var(--border);
        margin-bottom: 8px;
    }
    .live-val { font-family: 'JetBrains Mono', monospace; font-size: 1.1rem; font-weight: 700; }

    .step-badge {
        background: var(--bg-card); border: 1px solid var(--accent-cyan);
        border-radius: 8px; padding: 8px 16px;
        font-family: 'JetBrains Mono', monospace;
        color: var(--accent-cyan); font-size: 0.9rem; display: inline-block;
    }

    .flow-box {
        background: var(--bg-card); border: 1px solid var(--border);
        border-radius: 8px; padding: 10px; text-align: center;
        font-size: 0.75rem; letter-spacing: 1px; color: var(--text-secondary);
    }
    .flow-box.active { border-color: var(--accent-cyan); color: var(--accent-cyan); }

    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
MODEL_DIR          = "Models"
SCOOTER_MASS       = 90.0
SCOOTER_BATTERY_WH = 446.0
HISTORY_LEN        = 300
TEMP_WARN          = 80.0
TEMP_CRITICAL      = 100.0
SOC_WARN           = 25.0
SOC_CRITICAL       = 10.0

# ─────────────────────────────────────────────
#  STOCHASTIC TRIP GENERATOR
# ─────────────────────────────────────────────
def generate_stochastic_trip(scenario, total_steps=5000, seed=None):
    """
    Generates realistic dynamic driving inputs using:
    - Base Driver Intent  (deterministic pattern per scenario)
    - AR(1) Correlated Gaussian Noise  (smooth random walk)
    - Dynamic road slope  (very slow random walk)
    - Auto regenerative braking  (derived from throttle)
    - Battery temperature  (rises with energy use, falls when idle)

    This properly exercises the LSTM's temporal memory by creating
    realistic transient states — acceleration, cruise, braking, stops.
    """
    if seed is not None:
        np.random.seed(seed)

    t = np.arange(total_steps)

    # ── 1. Base Driver Intent per Scenario ──
    if scenario == "Urban Commute (Stop & Go)":
        # Periodic bursts — traffic light pattern
        base = (np.sin(t / 40) > 0).astype(float) * 55.0
        # Add some variation — not every green light is the same
        phase_shift = np.sin(t / 200) * 15.0
        base = np.clip(base + phase_shift, 0, 100)

    elif scenario == "Highway Cruise":
        # Ramp up then hold steady with minor variations
        base = np.full(total_steps, 72.0)
        base[:200]  = np.linspace(0, 72, 200)     # ramp up
        # Slight speed maintenance variations
        base += np.sin(t / 150) * 8.0
        base = np.clip(base, 0, 100)

    elif scenario == "Aggressive Rider":
        # Hard bursts, fast transitions
        base = (np.sin(t / 18) > 0.2).astype(float) * 92.0
        base += (np.sin(t / 7) > 0.5).astype(float) * 8.0
        base = np.clip(base, 0, 100)

    elif scenario == "Hill Climb & Descent":
        # Moderate throttle going up, light throttle coming down
        hill_cycle = total_steps // 4
        base = np.zeros(total_steps)
        for i in range(4):
            s, e = i * hill_cycle, (i+1) * hill_cycle
            if i % 2 == 0:
                base[s:e] = np.linspace(30, 75, e-s)   # climbing
            else:
                base[s:e] = np.linspace(20, 5, e-s)    # descending
        base = np.clip(base, 0, 100)

    else:  # Random Wander
        base = np.full(total_steps, 40.0)

    # ── 2. AR(1) Correlated Gaussian Noise (Box-Muller equivalent) ──
    # throttle[t] = 0.95 * noise[t-1] + gaussian * amplitude
    # The 0.95 "memory" factor creates smooth, realistic transitions
    raw_gaussian = np.random.normal(0, 1, total_steps)
    noise        = np.zeros(total_steps)
    alpha        = 0.1      # smoothness — higher = more chaotic
    amplitude    = 12.0     # max deviation from base signal

    for i in range(1, total_steps):
        noise[i] = (noise[i-1] * 0.95) + (raw_gaussian[i] * amplitude * alpha)

    throttle = np.clip(base + noise, 0, 100)

    # ── 3. Dynamic Road Slope (very slow random walk) ──
    # Hills don't change fast — slope evolves over hundreds of steps
    slope_noise = np.zeros(total_steps)
    slope_raw   = np.random.normal(0, 1, total_steps)
    for i in range(1, total_steps):
        slope_noise[i] = slope_noise[i-1] * 0.998 + slope_raw[i] * 0.002

    if scenario == "Hill Climb & Descent":
        # Override with explicit hill profile
        hill_cycle = total_steps // 4
        slope_base = np.zeros(total_steps)
        for i in range(4):
            s, e = i * hill_cycle, (i+1) * hill_cycle
            if i % 2 == 0:
                slope_base[s:e] = np.linspace(0.01, 0.15, e-s)
            else:
                slope_base[s:e] = np.linspace(0.15, -0.05, e-s)
        slope = np.clip(slope_base + slope_noise * 0.02, -0.20, 0.20)
    else:
        slope = np.clip(slope_noise, -0.15, 0.15)

    # ── 4. Regenerative Braking (auto-derived) ──
    # Apply 50% regen when throttle < 5% — mirrors real scooter behaviour
    regen = np.where(throttle < 5.0, 0.5, 0.0)

    return throttle, slope, regen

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

        dyn_model  = joblib.load(os.path.join(MODEL_DIR, "dynamics_model.joblib"))
        dyn_scaler = joblib.load(os.path.join(MODEL_DIR, "dynamics_scaler.joblib"))

        rng_model  = joblib.load(os.path.join(MODEL_DIR, "range_model.joblib"))
        rng_scaler = joblib.load(os.path.join(MODEL_DIR, "range_scaler.joblib"))

        return {
            'ctrl_model'   : ctrl_model,   'ctrl_scaler'  : ctrl_scaler,
            'motor_model'  : motor_model,  'motor_feat_sc': motor_feat_sc,
            'motor_tgt_sc' : motor_tgt_sc, 'motor_config' : motor_config,
            'dyn_model'    : dyn_model,    'dyn_scaler'   : dyn_scaler,
            'rng_model'    : rng_model,    'rng_scaler'   : rng_scaler,
        }, None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────
#  DIGITAL TWIN — ONE STEP
# ─────────────────────────────────────────────
def run_dt_step(models, state, throttle, slope, ambient, trip_type, regen):
    s = state.copy()

    # ── Controller ──
    ctrl_input = np.array([[
        s['throttle_proxy'], s['i_d_prev'], s['i_q_prev'],
        s['motor_speed_prev'], s['pm_prev'], s['stator_winding_prev'],
        ambient, s['duty_cycle_prev'],
    ]])
    ctrl_sc   = models['ctrl_scaler'].transform(ctrl_input)
    ctrl_pred = models['ctrl_model'].predict(ctrl_sc)
    u_d = float(ctrl_pred[0, 0])
    u_q = float(ctrl_pred[0, 1])

    # ── Motor Performance (LSTM) ──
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
    seq = s['motor_seq_buffer'].copy()
    seq = np.roll(seq, -1, axis=0)
    seq[-1] = motor_row_sc[0]
    s['motor_seq_buffer'] = seq

    seq_input     = seq[np.newaxis, :, :]
    motor_pred_sc = models['motor_model'].predict(seq_input, verbose=0)
    motor_pred    = models['motor_tgt_sc'].inverse_transform(motor_pred_sc)[0]

    i_d      = float(motor_pred[0])
    i_q      = float(motor_pred[1])
    torque   = float(motor_pred[2])
    rpm      = float(motor_pred[3])
    pm_temp  = float(motor_pred[4])
    stator_t = float(motor_pred[5])

    # ── Vehicle Dynamics ──
    dyn_input = np.array([[
        throttle, s['velocity_prev'], s['velocity_prev'] / 3.6,
        s['accel_prev'], s['torque_prev'],
        slope, regen, ambient, trip_type
    ]])
    dyn_sc   = models['dyn_scaler'].transform(dyn_input)
    dyn_pred = models['dyn_model'].predict(dyn_sc)[0]
    velocity = float(np.clip(dyn_pred[0], 0, 150))
    accel    = float(dyn_pred[1])
    dyn_torq = float(dyn_pred[2])

    # ── Battery temperature — rises with energy use, cools when idle ──
    # Simple thermal model for battery: T_bat slowly tracks ambient + load
    energy_load   = abs(i_q) * 0.001      # proxy for heat generation
    cooling_rate  = 0.002
    new_bat_temp  = (s['battery_temp']
                     + energy_load
                     - cooling_rate * (s['battery_temp'] - ambient))
    new_bat_temp  = float(np.clip(new_bat_temp, ambient, 60.0))

    # ── Range Management ──
    rng_input = np.array([[
        throttle, velocity, accel, dyn_torq,
        slope, regen, new_bat_temp, ambient,
        s['soc_prev'], s['energy_norm_prev'],
        s['velocity_prev'], trip_type
    ]])
    rng_sc   = models['rng_scaler'].transform(rng_input)
    rng_pred = models['rng_model'].predict(rng_sc)[0]
    soc      = float(np.clip(rng_pred[0], 0, 100))
    energy_n = float(rng_pred[2])

    # ── Derived quantities ──
    v_phase   = float(np.sqrt(u_d**2 + u_q**2))
    duty      = float(np.clip(v_phase / 48.0, 0, 1))
    iq_max    = 250.0
    thr_proxy = float((i_q / iq_max) * 100)
    omega     = rpm * (2 * np.pi / 60)
    t_load    = float(torque
                      - 0.0011 * omega / max(0.1, 0.5)
                      - 0.0015 * omega)

    scooter_energy = abs(energy_n) * SCOOTER_MASS
    speed_ms       = max(velocity / 3.6, 0.01)
    steps_per_km   = 1000 / (speed_ms * 0.1)
    energy_per_km  = scooter_energy * steps_per_km
    remaining_km   = float(np.clip(
        (soc / 100.0 * SCOOTER_BATTERY_WH) / max(energy_per_km, 0.5),
        0, 100))

    return {
        # Controller state (feedback)
        'throttle_proxy'     : thr_proxy,
        'i_d_prev'           : i_d,
        'i_q_prev'           : i_q,
        'motor_speed_prev'   : rpm,
        'pm_prev'            : pm_temp,
        'stator_winding_prev': stator_t,
        'stator_tooth_prev'  : s['stator_tooth_prev'],
        'stator_yoke_prev'   : s['stator_yoke_prev'],
        'duty_cycle_prev'    : duty,
        't_load'             : t_load,
        # Dynamics state
        'velocity_prev'      : velocity,
        'accel_prev'         : accel,
        'torque_prev'        : dyn_torq,
        # Range state
        'soc_prev'           : soc,
        'energy_norm_prev'   : energy_n,
        'battery_temp'       : new_bat_temp,
        # LSTM buffer
        'motor_seq_buffer'   : s['motor_seq_buffer'],
        # Display outputs
        'u_d': u_d,        'u_q': u_q,
        'i_d': i_d,        'i_q': i_q,
        'torque': torque,  'rpm': rpm,
        'pm_temp': pm_temp, 'stator_temp': stator_t,
        'velocity': velocity, 'accel': accel,
        'soc': soc,        'energy_norm': energy_n,
        'remaining_km': remaining_km,
        'duty_cycle': duty, 'v_phase': v_phase,
        'battery_temp': new_bat_temp,
        'slope': slope,    'regen': regen,
        'throttle': throttle,
    }

# ─────────────────────────────────────────────
#  SESSION STATE HELPERS
# ─────────────────────────────────────────────
def init_state(models, ambient, soc_start):
    SEQ_LEN = models['motor_config']['seq_len']
    return {
        'throttle_proxy': 0.0, 'i_d_prev': 0.0, 'i_q_prev': 0.0,
        'motor_speed_prev': 0.0, 'pm_prev': float(ambient),
        'stator_winding_prev': float(ambient),
        'stator_tooth_prev': float(ambient), 'stator_yoke_prev': float(ambient),
        'duty_cycle_prev': 0.0, 't_load': 0.0,
        'velocity_prev': 0.0, 'accel_prev': 0.0, 'torque_prev': 0.0,
        'soc_prev': float(soc_start), 'energy_norm_prev': 0.0,
        'battery_temp': float(ambient),
        'motor_seq_buffer': np.zeros((SEQ_LEN, 12), dtype=np.float32),
        'u_d': 0.0, 'u_q': 0.0, 'i_d': 0.0, 'i_q': 0.0,
        'torque': 0.0, 'rpm': 0.0,
        'pm_temp': float(ambient), 'stator_temp': float(ambient),
        'velocity': 0.0, 'accel': 0.0,
        'soc': float(soc_start), 'energy_norm': 0.0,
        'remaining_km': float(soc_start / 100.0 * SCOOTER_BATTERY_WH / 16.6),
        'duty_cycle': 0.0, 'v_phase': 0.0,
        'slope': 0.0, 'regen': 0.0, 'throttle': 0.0,
    }

def init_history():
    return {k: [] for k in [
        'step', 'throttle', 'slope', 'regen',
        'u_d', 'u_q', 'v_phase', 'duty_cycle',
        'i_d', 'i_q', 'torque', 'rpm', 'pm_temp', 'stator_temp',
        'velocity', 'accel', 'soc', 'remaining_km',
        'energy_norm', 'battery_temp',
    ]}

def append_history(history, step, state):
    history['step'].append(step)
    for k in ['throttle', 'slope', 'regen',
              'u_d', 'u_q', 'v_phase', 'duty_cycle',
              'i_d', 'i_q', 'torque', 'rpm', 'pm_temp', 'stator_temp',
              'velocity', 'accel', 'soc', 'remaining_km',
              'energy_norm', 'battery_temp']:
        history[k].append(state.get(k, 0.0))
    if len(history['step']) > HISTORY_LEN:
        for k in history:
            history[k] = history[k][-HISTORY_LEN:]
    return history

# ─────────────────────────────────────────────
#  CHART HELPERS
# ─────────────────────────────────────────────
def make_gauge(value, title, min_val, max_val, unit,
               warn=None, critical=None, color='#00d4ff'):
    if critical and value >= critical: bar_color = '#ff3366'
    elif warn and value >= warn:       bar_color = '#ff6b35'
    else:                              bar_color = color

    steps = [{'range': [min_val, max_val], 'color': '#1a2235'}]
    threshold = None
    if warn:
        steps = [{'range': [min_val, warn], 'color': '#1a2235'},
                 {'range': [warn, critical or max_val], 'color': '#2a1a1a'}]
        if critical:
            steps.append({'range': [critical, max_val], 'color': '#3a0a0a'})
        threshold = {'line': {'color': '#ff3366', 'width': 2},
                     'thickness': 0.75, 'value': critical or warn}

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': f' {unit}',
                'font': {'size': 18, 'color': '#e8f0fe', 'family': 'JetBrains Mono'}},
        title={'text': title,
               'font': {'size': 11, 'color': '#8899aa', 'family': 'Rajdhani'}},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickcolor': '#8899aa',
                     'tickfont': {'size': 9, 'color': '#8899aa'}, 'nticks': 5},
            'bar': {'color': bar_color, 'thickness': 0.25},
            'bgcolor': 'rgba(0,0,0,0)', 'bordercolor': '#2a3a4a',
            'steps': steps, 'threshold': threshold,
        }
    ))
    fig.update_layout(
        height=180, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e8f0fe',
    )
    return fig

def make_line(history, key, title, unit, color='#00d4ff',
              warn_line=None, crit_line=None, fill=True):
    fig = go.Figure()
    x, y = history['step'], history[key]
    fillcolor = color + '18'

    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color=color, width=2),
        fill='tozeroy' if fill else 'none',
        fillcolor=fillcolor if fill else None,
        name=title
    ))
    if warn_line:
        fig.add_hline(y=warn_line, line_dash='dash', line_color='#ff6b35',
                      line_width=1, annotation_text='WARN',
                      annotation_font_color='#ff6b35', annotation_font_size=9)
    if crit_line:
        fig.add_hline(y=crit_line, line_dash='dash', line_color='#ff3366',
                      line_width=1, annotation_text='CRIT',
                      annotation_font_color='#ff3366', annotation_font_size=9)
    fig.update_layout(
        height=160, margin=dict(l=40, r=10, t=25, b=30),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        title=dict(text=f'{title} ({unit})',
                   font=dict(size=10, color='#8899aa', family='Rajdhani')),
        xaxis=dict(showgrid=False, color='#8899aa',
                   tickfont=dict(size=8), title='Step'),
        yaxis=dict(showgrid=True, gridcolor='#1a2235',
                   color='#8899aa', tickfont=dict(size=8)),
    )
    return fig

def make_throttle_preview(throttle_arr, current_idx, window=150):
    """Shows upcoming throttle profile so user sees what's coming."""
    start = current_idx
    end   = min(current_idx + window, len(throttle_arr))
    x     = np.arange(end - start)
    y     = throttle_arr[start:end]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color='#ff6b35', width=1.5),
        fill='tozeroy', fillcolor='#ff6b3518',
    ))
    fig.add_vline(x=0, line_color='#00d4ff', line_width=2)
    fig.update_layout(
        height=90, margin=dict(l=0, r=0, t=5, b=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis=dict(showgrid=False, visible=False),
        yaxis=dict(range=[0, 105], showgrid=False,
                   tickfont=dict(size=7, color='#8899aa')),
        annotations=[dict(
            text="← NOW", x=2, y=max(y[:5]) if len(y) > 0 else 50,
            showarrow=False, font=dict(size=8, color='#00d4ff')
        )]
    )
    return fig

def make_soc_bar(soc):
    color = '#ff3366' if soc < SOC_CRITICAL else \
            '#ff6b35' if soc < SOC_WARN     else \
            '#00d4ff' if soc < 60           else '#00ff88'
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[soc], y=[''], orientation='h',
        marker_color=color, marker_line_width=0,
        text=[f'{soc:.1f}%'], textposition='inside',
        textfont=dict(size=14, color='white', family='JetBrains Mono'),
    ))
    fig.add_trace(go.Bar(
        x=[100 - soc], y=[''], orientation='h',
        marker_color='#1a2235', marker_line_width=0, showlegend=False,
    ))
    fig.update_layout(
        height=55, barmode='stack',
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
    )
    return fig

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
models, load_error = load_all_models()

# ── Header ──
st.markdown("""
<div class="dt-header">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <div>
            <p class="dt-title">⚡ E-Scooter Digital Twin</p>
            <p class="dt-subtitle">DATA-DRIVEN VIRTUAL SIMULATION PLATFORM — 4 ML MODELS IN FEEDBACK LOOP</p>
        </div>
        <div style="text-align:right;">
            <span class="dt-status">● SYSTEM ONLINE</span>
            <p style="color:#8899aa; font-size:0.75rem; margin:4px 0 0 0; letter-spacing:1px;">
                CONTROLLER · MOTOR LSTM · DYNAMICS · RANGE
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.error(f"Failed to load models: {load_error}")
    st.stop()

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <p style="font-family:Rajdhani; font-size:1.1rem; color:#00d4ff;
              letter-spacing:2px; text-transform:uppercase;
              border-bottom:1px solid #2a3a4a; padding-bottom:8px;">
    ⚙ Control Panel
    </p>""", unsafe_allow_html=True)

    # ── Input Mode ──
    st.markdown("**Input Mode**")
    input_mode = st.radio(
        "Mode",
        ["Manual Slider", "Stochastic Simulation"],
        label_visibility="collapsed"
    )

    # ── Manual Mode ──
    if input_mode == "Manual Slider":
        st.markdown("**Rider Input**")
        throttle  = st.slider("Throttle (%)", 0, 100, 40, 1)
        regen     = st.slider("Regen Braking", 0.0, 1.0, 0.0, 0.1)
        st.markdown("**Road Conditions**")
        slope     = st.slider("Slope (rise/run)", -0.20, 0.20, 0.00, 0.01,
                               format="%.2f")
        trip_type_str = st.selectbox("Season", ["Summer", "Winter"])
        trip_type_val = 0 if trip_type_str == "Summer" else 1
        ambient   = st.slider("Ambient Temp (°C)", -10, 45, 25, 1)

    # ── Stochastic Mode ──
    else:
        st.markdown("**Driving Profile**")
        scenario = st.selectbox("Select Scenario", [
            "Urban Commute (Stop & Go)",
            "Highway Cruise",
            "Aggressive Rider",
            "Hill Climb & Descent",
            "Random Wander",
        ])
        trip_type_str = st.selectbox("Season", ["Summer", "Winter"])
        trip_type_val = 0 if trip_type_str == "Summer" else 1
        ambient = st.slider("Ambient Temp (°C)", -10, 45, 25, 1)

        # Generate arrays when scenario changes
        scenario_key = f"{scenario}_{trip_type_str}"
        if ('current_scenario' not in st.session_state or
                st.session_state.current_scenario != scenario_key):
            seed = hash(scenario_key) % 10000
            arr_t, arr_s, arr_r = generate_stochastic_trip(scenario, seed=seed)
            st.session_state.throttle_arr     = arr_t
            st.session_state.slope_arr        = arr_s
            st.session_state.regen_arr        = arr_r
            st.session_state.current_scenario = scenario_key

        # Fetch current values
        idx      = st.session_state.get('dt_step', 0) % len(st.session_state.throttle_arr)
        throttle = float(st.session_state.throttle_arr[idx])
        slope    = float(st.session_state.slope_arr[idx])
        regen    = float(st.session_state.regen_arr[idx])

        # Live display
        thr_color = '#ff3366' if throttle > 80 else '#ff6b35' if throttle > 50 else '#00d4ff'
        slp_color = '#ff6b35' if abs(slope) > 0.10 else '#ffd700' if abs(slope) > 0.05 else '#00ff88'
        st.markdown(f"""
        <div class="live-input-box">
            <div style="font-size:0.7rem; color:#8899aa; letter-spacing:1px;">THROTTLE</div>
            <div class="live-val" style="color:{thr_color};">{throttle:.1f}%</div>
        </div>
        <div class="live-input-box">
            <div style="font-size:0.7rem; color:#8899aa; letter-spacing:1px;">ROAD SLOPE</div>
            <div class="live-val" style="color:{slp_color};">{slope*100:+.1f}%</div>
        </div>
        <div class="live-input-box">
            <div style="font-size:0.7rem; color:#8899aa; letter-spacing:1px;">REGEN BRAKING</div>
            <div class="live-val" style="color:#00ff88;">{regen*100:.0f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Throttle preview chart
        st.markdown("<div style='font-size:0.7rem; color:#8899aa; letter-spacing:1px; margin-top:8px;'>UPCOMING THROTTLE (next 150 steps)</div>", unsafe_allow_html=True)
        st.plotly_chart(
            make_throttle_preview(st.session_state.throttle_arr, idx),
            use_container_width=True, key="thr_preview"
        )

    # ── Common Settings ──
    st.markdown("---")
    st.markdown("**Starting Conditions**")
    soc_init = st.slider("Starting SoC (%)", 10, 100, 80, 1)

    st.markdown("---")
    st.markdown("**Simulation Control**")
    run_mode  = st.selectbox("Mode", ["Manual Step", "Auto Run"])
    if run_mode == "Auto Run":
        speed     = st.select_slider("Speed", ["Slow", "Normal", "Fast"], value="Normal")
        delay_map = {"Slow": 0.8, "Normal": 0.2, "Fast": 0.02}
        run_delay = delay_map[speed]
    else:
        run_delay = 0.0

    st.markdown("---")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        reset    = st.button("↺ Reset", use_container_width=True)
    with col_r2:
        step_btn = st.button("▶ Step", use_container_width=True,
                             disabled=(run_mode == "Auto Run"))

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.7rem; color:#8899aa; letter-spacing:1px; line-height:1.8;">
    <div style="color:#00d4ff; margin-bottom:4px;">MODEL PIPELINE</div>
    Throttle → CONTROLLER (XGBoost)<br>
    u_d,u_q → MOTOR (LSTM seq=50)<br>
    speed,slope → DYNAMICS (XGBoost)<br>
    v,τ,T → RANGE (XGBoost)<br>
    <div style="color:#00ff88; margin-top:6px;">← Feedback loop active</div>
    </div>""", unsafe_allow_html=True)

# ── Init / Reset ──
if reset or 'dt_state' not in st.session_state:
    st.session_state.dt_state   = init_state(models, ambient, soc_init)
    st.session_state.dt_history = init_history()
    st.session_state.dt_step    = 0
    st.session_state.alerts     = []

state   = st.session_state.dt_state
history = st.session_state.dt_history

# ── Step Execution ──
def execute_step():
    s = run_dt_step(
        models, st.session_state.dt_state,
        throttle, slope, ambient, trip_type_val, regen
    )
    st.session_state.dt_state   = s
    st.session_state.dt_history = append_history(
        st.session_state.dt_history,
        st.session_state.dt_step, s
    )
    st.session_state.dt_step += 1

    # Alerts
    alerts = []
    if s['pm_temp'] >= TEMP_CRITICAL:
        alerts.append(('danger', f"⚠ CRITICAL: Rotor temp {s['pm_temp']:.1f}°C — reduce throttle immediately"))
    elif s['pm_temp'] >= TEMP_WARN:
        alerts.append(('warning', f"△ WARNING: Rotor temp {s['pm_temp']:.1f}°C — approaching thermal limit"))
    if s['stator_temp'] >= TEMP_CRITICAL:
        alerts.append(('danger', f"⚠ CRITICAL: Stator temp {s['stator_temp']:.1f}°C"))
    elif s['stator_temp'] >= TEMP_WARN:
        alerts.append(('warning', f"△ WARNING: Stator temp {s['stator_temp']:.1f}°C"))
    if s['soc'] <= SOC_CRITICAL:
        alerts.append(('danger', f"⚠ BATTERY CRITICAL: {s['soc']:.1f}% — {s['remaining_km']:.1f} km left"))
    elif s['soc'] <= SOC_WARN:
        alerts.append(('warning', f"△ LOW BATTERY: {s['soc']:.1f}% — {s['remaining_km']:.1f} km remaining"))
    if not alerts:
        alerts.append(('ok', f"✓ All systems nominal — {s['remaining_km']:.1f} km range remaining"))
    st.session_state.alerts = alerts

if (run_mode == "Manual Step" and step_btn) or run_mode == "Auto Run":
    execute_step()
    state   = st.session_state.dt_state
    history = st.session_state.dt_history

# ── Step Counter ──
sc1, sc2, sc3 = st.columns([1, 2, 1])
with sc2:
    mode_label = f"STOCHASTIC: {st.session_state.get('current_scenario','')[:20]}" \
                 if input_mode == "Stochastic Simulation" else "MANUAL MODE"
    st.markdown(f"""
    <div style="text-align:center; margin-bottom:8px;">
        <span class="step-badge">
            STEP {st.session_state.dt_step:05d} &nbsp;|&nbsp;
            T = {st.session_state.dt_step * 0.1:.1f}s &nbsp;|&nbsp;
            {mode_label}
        </span>
    </div>""", unsafe_allow_html=True)

# ── Alerts ──
for alert_type, msg in st.session_state.get('alerts', []):
    if   alert_type == 'danger':  st.markdown(f'<div class="alert-banner">{msg}</div>', unsafe_allow_html=True)
    elif alert_type == 'warning': st.markdown(f'<div class="warn-banner">{msg}</div>',  unsafe_allow_html=True)
    else:                         st.markdown(f'<div class="ok-banner">{msg}</div>',    unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  DASHBOARD SECTIONS
# ══════════════════════════════════════════════

# ── Live Metrics ──
st.markdown('<p class="section-header">LIVE METRICS</p>', unsafe_allow_html=True)
c1, c2, c3, c4, c5, c6 = st.columns(6)

pm_s  = 'danger'  if state['pm_temp'] >= TEMP_CRITICAL else 'warning' if state['pm_temp'] >= TEMP_WARN else 'normal'
soc_s = 'danger'  if state['soc'] <= SOC_CRITICAL      else 'warning' if state['soc'] <= SOC_WARN      else 'good'

with c1: st.markdown(metric_card("VEHICLE SPEED",  f"{state['velocity']:.1f}", "km/h", f"Accel: {state['accel']:+.2f} m/s²"), unsafe_allow_html=True)
with c2: st.markdown(metric_card("MOTOR RPM",      f"{state['rpm']:.0f}", "RPM",   f"Torque: {state['torque']:.1f} Nm"), unsafe_allow_html=True)
with c3: st.markdown(metric_card("ROTOR TEMP",     f"{state['pm_temp']:.1f}", "°C", f"Stator: {state['stator_temp']:.1f}°C", status=pm_s), unsafe_allow_html=True)
with c4: st.markdown(metric_card("BATTERY SoC",    f"{state['soc']:.1f}", "%",     f"Range: {state['remaining_km']:.1f} km", status=soc_s), unsafe_allow_html=True)
with c5: st.markdown(metric_card("PHASE VOLTAGE",  f"{state['v_phase']:.1f}", "V", f"u_d:{state['u_d']:.1f} u_q:{state['u_q']:.1f}"), unsafe_allow_html=True)
with c6: st.markdown(metric_card("DUTY CYCLE",     f"{state['duty_cycle']*100:.1f}", "%", f"I_q: {state['i_q']:.1f} A"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Gauges ──
st.markdown('<p class="section-header">GAUGES</p>', unsafe_allow_html=True)
g1, g2, g3, g4, g5 = st.columns(5)
with g1: st.plotly_chart(make_gauge(state['velocity'], "SPEED",      0, 80,   "km/h"),                                                   use_container_width=True, key="g_spd")
with g2: st.plotly_chart(make_gauge(state['rpm'],      "MOTOR RPM",  0, 6000, "RPM"),                                                    use_container_width=True, key="g_rpm")
with g3: st.plotly_chart(make_gauge(state['pm_temp'],  "ROTOR TEMP", 0, 130,  "°C",  warn=TEMP_WARN, critical=TEMP_CRITICAL, color='#ff6b35'), use_container_width=True, key="g_tmp")
with g4: st.plotly_chart(make_gauge(state['soc'],      "BATTERY SoC",0, 100,  "%",   warn=SOC_WARN,  critical=SOC_CRITICAL,  color='#00ff88'), use_container_width=True, key="g_soc")
with g5: st.plotly_chart(make_gauge(abs(state['torque']),"TORQUE",   0, 250,  "Nm",  color='#ffd700'),                                   use_container_width=True, key="g_trq")

st.markdown("<br>", unsafe_allow_html=True)

# ── Battery ──
st.markdown('<p class="section-header">BATTERY & RANGE</p>', unsafe_allow_html=True)
rb1, rb2, rb3, rb4 = st.columns([3, 1, 1, 1])
with rb1: st.plotly_chart(make_soc_bar(state['soc']), use_container_width=True, key="soc_bar")
with rb2: st.markdown(metric_card("REMAINING RANGE", f"{state['remaining_km']:.1f}", "km", f"Speed: {state['velocity']:.0f} km/h"), unsafe_allow_html=True)
with rb3: st.markdown(metric_card("BATTERY TEMP",    f"{state['battery_temp']:.1f}", "°C", f"Ambient: {ambient}°C"), unsafe_allow_html=True)
with rb4:
    e_wh = abs(state['energy_norm']) * SCOOTER_MASS
    st.markdown(metric_card("ENERGY/STEP", f"{e_wh*1000:.2f}", "mWh", "Scooter normalised"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── History Charts ──
if len(history['step']) > 2:

    # Motor subsystem
    st.markdown('<p class="section-header">MOTOR SUBSYSTEM — HISTORY</p>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1: st.plotly_chart(make_line(history, 'rpm',         'Motor RPM',    'RPM', '#00d4ff'),                                             use_container_width=True, key="h_rpm")
    with mc2: st.plotly_chart(make_line(history, 'torque',      'Torque',       'Nm',  '#ffd700'),                                             use_container_width=True, key="h_trq")
    with mc3: st.plotly_chart(make_line(history, 'pm_temp',     'Rotor Temp',   'C',   '#ff6b35', warn_line=TEMP_WARN, crit_line=TEMP_CRITICAL), use_container_width=True, key="h_tmp")
    with mc4: st.plotly_chart(make_line(history, 'stator_temp', 'Stator Temp',  'C',   '#ff9955', warn_line=TEMP_WARN),                         use_container_width=True, key="h_stmp")

    # Controller subsystem
    st.markdown('<p class="section-header">CONTROLLER SUBSYSTEM — HISTORY</p>', unsafe_allow_html=True)
    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1: st.plotly_chart(make_line(history, 'throttle',    'Throttle',     '%',   '#ff6b35'), use_container_width=True, key="h_thr")
    with cc2: st.plotly_chart(make_line(history, 'u_q',         'u_q Voltage',  'V',   '#88aaff'), use_container_width=True, key="h_uq")
    with cc3: st.plotly_chart(make_line(history, 'i_q',         'i_q Current',  'A',   '#ff88aa'), use_container_width=True, key="h_iq")
    with cc4: st.plotly_chart(make_line(history, 'duty_cycle',  'Duty Cycle',   '',    '#88ffaa'), use_container_width=True, key="h_dc")

    # Vehicle + Range
    st.markdown('<p class="section-header">VEHICLE DYNAMICS & RANGE — HISTORY</p>', unsafe_allow_html=True)
    vc1, vc2, vc3, vc4 = st.columns(4)
    with vc1: st.plotly_chart(make_line(history, 'velocity',     'Speed',       'km/h','#00ff88'),                                           use_container_width=True, key="h_vel")
    with vc2: st.plotly_chart(make_line(history, 'slope',        'Road Slope',  '',    '#ffd700', fill=False),                               use_container_width=True, key="h_slp")
    with vc3: st.plotly_chart(make_line(history, 'soc',          'Battery SoC', '%',   '#00d4ff', warn_line=SOC_WARN, crit_line=SOC_CRITICAL), use_container_width=True, key="h_soc")
    with vc4: st.plotly_chart(make_line(history, 'remaining_km', 'Range Left',  'km',  '#44ddff'),                                           use_container_width=True, key="h_rng")

# ── Flow Diagram ──
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<p class="section-header">DIGITAL TWIN FEEDBACK LOOP</p>', unsafe_allow_html=True)

f1, fa1, f2, fa2, f3, fa3, f4 = st.columns([2, 0.3, 2, 0.3, 2, 0.3, 2])
flow_html = lambda title, algo, io: f"""
<div class="flow-box active">
    <div style="color:#00d4ff; font-size:0.9rem; font-weight:700;">{title}</div>
    <div style="color:#8899aa; font-size:0.7rem; margin-top:2px;">{algo}</div>
    <div style="color:#e8f0fe; font-size:0.72rem; margin-top:6px;">{io}</div>
</div>"""
arrow_html = '<div style="text-align:center; color:#00d4ff; font-size:1.5rem; margin-top:20px;">→</div>'

with f1:  st.markdown(flow_html("CONTROLLER",  "XGBoost",     "throttle → u_d, u_q"),         unsafe_allow_html=True)
with fa1: st.markdown(arrow_html, unsafe_allow_html=True)
with f2:  st.markdown(flow_html("MOTOR",       "LSTM (×50)",  "u_d,u_q → i,τ,ω,T"),          unsafe_allow_html=True)
with fa2: st.markdown(arrow_html, unsafe_allow_html=True)
with f3:  st.markdown(flow_html("DYNAMICS",    "XGBoost",     "throttle,slope → v,a"),        unsafe_allow_html=True)
with fa3: st.markdown(arrow_html, unsafe_allow_html=True)
with f4:  st.markdown(flow_html("RANGE",       "XGBoost",     "v,τ,T → SoC, km"),             unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; margin-top:8px; color:#8899aa; font-size:0.75rem; letter-spacing:1px;">
    ↺ FEEDBACK: i_d, i_q, ω, T_pm → Controller input next step &nbsp;|&nbsp;
    v, τ, SoC → Range input next step
</div>""", unsafe_allow_html=True)

# ── Auto rerun ──
if run_mode == "Auto Run":
    if state.get('soc', 0) > 0.5:
        time.sleep(run_delay)
        st.rerun()
    else:
        st.markdown('<div class="alert-banner">⚠ BATTERY DEPLETED — Press Reset to restart.</div>', unsafe_allow_html=True)
