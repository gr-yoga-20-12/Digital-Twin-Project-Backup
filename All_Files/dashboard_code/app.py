"""
E-Scooter Digital Twin Dashboard
==================================
Upload a scenario CSV → simulation runs live →
gauges and graphs update in real time →
final trip summary with 4 analytical graphs at completion →
export everything (CSV + graphs + summary) as a ZIP.

Run:
    streamlit run app.py

Required folder structure:
    Models/       ← trained model files
    styles.py
    models.py
    charts.py
    state.py
    app.py        ← this file
"""

import io
import zipfile

import streamlit as st
import pandas as pd
import numpy as np
import time

from styles import inject_css
from models import (load_all_models, init_state,
                    run_dt_step, compute_alerts,
                    TEMP_WARN, TEMP_CRITICAL,
                    SOC_WARN, SOC_CRITICAL,
                    SCOOTER_MASS, SCOOTER_BATTERY_WH)
from charts import (
    make_gauge, make_soc_bar, metric_card,
    make_speed_throttle_regen_chart,
    make_battery_consumption_chart,
    make_regen_detail_chart,
    make_range_estimation_chart,
)
from state import init_history, append_history

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="E-Scooter Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_css()

# ─────────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────────
models, load_error = load_all_models()

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="dt-header">
    <div style="display:flex;justify-content:space-between;align-items:center;">
        <div>
            <p class="dt-title">E-Scooter Digital Twin</p>
            <p class="dt-subtitle">
                DATA-DRIVEN VIRTUAL SIMULATION — 4 ML MODELS IN FEEDBACK LOOP
            </p>
        </div>
        <div style="text-align:right;">
            <span class="dt-status">SYSTEM ONLINE</span>
            <p style="color:#8899aa;font-size:0.75rem;margin:4px 0 0 0;letter-spacing:1px;">
                CONTROLLER · MOTOR LSTM · DYNAMICS LSTM · RANGE LSTM
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.error(f"Failed to load models: {load_error}")
    st.info("Ensure all model files are in the Models/ folder.")
    st.stop()

# ─────────────────────────────────────────────
#  CONTROLS — on main page (always visible)
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">UPLOAD & CONFIGURE</p>',
            unsafe_allow_html=True)

up_col1, up_col2, up_col3 = st.columns([3, 1, 1])
with up_col1:
    uploaded_file = st.file_uploader(
        "Choose a scenario CSV file",
        type=["csv"],
        label_visibility="visible"
    )
with up_col2:
    soc_init = st.slider("Starting SoC (%)", 10, 100, 80, 1)
with up_col3:
    speed = st.select_slider(
        "Simulation Speed",
        ["Slow", "Normal", "Fast", "Instant"],
        value="Normal"
    )

delay_map   = {"Slow": 0.3,  "Normal": 0.05, "Fast": 0.005, "Instant": 0.0}
refresh_map = {"Slow": 1,    "Normal": 5,    "Fast": 20,    "Instant": 100}
run_delay     = delay_map[speed]
refresh_every = refresh_map[speed]

btn_c1, btn_c2, btn_c3 = st.columns([2, 1, 2])
with btn_c1:
    run_btn = st.button("Run Simulation",
                         use_container_width=True, type="primary")
with btn_c2:
    reset_btn = st.button("Reset",
                           use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────
#  SIDEBAR — model info only
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <p style="font-family:Rajdhani;font-size:1.1rem;color:#00d4ff;
              letter-spacing:2px;text-transform:uppercase;
              border-bottom:1px solid #2a3a4a;padding-bottom:8px;">
    Model Pipeline
    </p>""", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.75rem;color:#8899aa;
                letter-spacing:1px;line-height:2.0;">
    <b style="color:#e8f0fe;">Controller</b> — XGBoost<br>
    &nbsp;&nbsp;throttle → u_d, u_q<br><br>
    <b style="color:#e8f0fe;">Motor</b> — LSTM (seq=50)<br>
    &nbsp;&nbsp;u_d, u_q → i, torque, RPM, T<br><br>
    <b style="color:#e8f0fe;">Dynamics</b> — LSTM (seq=150)<br>
    &nbsp;&nbsp;15s history → velocity, accel<br><br>
    <b style="color:#e8f0fe;">Range</b> — LSTM (seq=200)<br>
    &nbsp;&nbsp;20s history → SoC, remaining km<br><br>
    <div style="color:#00ff88;">Feedback loop active</div>
    </div>
    <hr style="border-color:#2a3a4a;margin:16px 0;">
    <div style="font-size:0.65rem;color:#8899aa;
                letter-spacing:1px;line-height:1.8;">
    <b style="color:#8899aa;">CSV COLUMNS NEEDED</b><br>
    step · time_s · throttle<br>
    slope · regen · ambient_temp<br>
    trip_type (0=Summer, 1=Winter)
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  RESET
# ─────────────────────────────────────────────
if reset_btn:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ─────────────────────────────────────────────
#  NO FILE — LANDING SCREEN
# ─────────────────────────────────────────────
if uploaded_file is None:
    st.markdown("""
    <div style="background:#1a2235;border:1px solid #2a3a4a;border-radius:12px;
                padding:50px 40px;text-align:center;margin-top:30px;">
        <div style="font-size:2.5rem;margin-bottom:20px;">📂</div>
        <div style="font-family:Rajdhani;font-size:1.3rem;color:#00d4ff;
                    letter-spacing:2px;text-transform:uppercase;">
            Upload a Scenario CSV to Begin
        </div>
        <div style="color:#8899aa;font-size:0.9rem;margin-top:14px;
                    line-height:2.0;max-width:500px;
                    margin-left:auto;margin-right:auto;">
            1. Run one of the <b style="color:#e8f0fe;">generate_*.py</b>
               scripts to create a scenario CSV<br>
            2. Upload it using the uploader above<br>
            3. Set Starting SoC and Simulation Speed<br>
            4. Click <b style="color:#00d4ff;">Run Simulation</b><br>
            5. After completion — export all results as ZIP
        </div>
        <div style="margin-top:24px;display:flex;justify-content:center;
                    gap:10px;flex-wrap:wrap;">
            <span style="background:#0a0e1a;border:1px solid #2a3a4a;
                         border-radius:6px;padding:6px 14px;
                         color:#8899aa;font-size:0.78rem;">
                urban_commute_inputs.csv
            </span>
            <span style="background:#0a0e1a;border:1px solid #2a3a4a;
                         border-radius:6px;padding:6px 14px;
                         color:#8899aa;font-size:0.78rem;">
                highway_cruise_inputs.csv
            </span>
            <span style="background:#0a0e1a;border:1px solid #2a3a4a;
                         border-radius:6px;padding:6px 14px;
                         color:#8899aa;font-size:0.78rem;">
                aggressive_rider_inputs.csv
            </span>
            <span style="background:#0a0e1a;border:1px solid #2a3a4a;
                         border-radius:6px;padding:6px 14px;
                         color:#8899aa;font-size:0.78rem;">
                hill_climb_inputs.csv
            </span>
            <span style="background:#0a0e1a;border:1px solid #2a3a4a;
                         border-radius:6px;padding:6px 14px;
                         color:#8899aa;font-size:0.78rem;">
                winter_cold_start_inputs.csv
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
#  PARSE CSV
# ─────────────────────────────────────────────
try:
    df_input = pd.read_csv(uploaded_file)
    required = ['throttle', 'slope', 'regen', 'ambient_temp', 'trip_type']
    missing  = [c for c in required if c not in df_input.columns]
    if missing:
        st.error(f"CSV missing columns: {missing}")
        st.stop()
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

scenario_name = (uploaded_file.name
                 .replace('_inputs.csv', '')
                 .replace('_', ' ').title())
total_steps = len(df_input)

# ─────────────────────────────────────────────
#  CSV INFO BAR
# ─────────────────────────────────────────────
i1, i2, i3, i4, i5 = st.columns(5)
with i1: st.markdown(metric_card("SCENARIO",
                      scenario_name[:14], "",
                      "Loaded"), unsafe_allow_html=True)
with i2: st.markdown(metric_card("TOTAL STEPS",
                      f"{total_steps:,}", "",
                      f"{total_steps*0.1:.0f}s trip"),
                      unsafe_allow_html=True)
with i3: st.markdown(metric_card("STARTING SOC",
                      f"{soc_init}", "%",
                      "User set"), unsafe_allow_html=True)
with i4: st.markdown(metric_card("THROTTLE RANGE",
                      f"{df_input['throttle'].min():.0f}–"
                      f"{df_input['throttle'].max():.0f}", "%",
                      "From CSV"), unsafe_allow_html=True)
with i5: st.markdown(metric_card("SEASON",
                      "Winter" if df_input['trip_type'].iloc[0] == 1
                      else "Summer", "",
                      f"trip_type={df_input['trip_type'].iloc[0]}"),
                      unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PLACEHOLDERS — live-updating sections
# ─────────────────────────────────────────────
ph_progress = st.empty()
ph_step     = st.empty()
ph_alerts   = st.empty()
ph_metrics  = st.empty()
ph_gauges   = st.empty()
ph_soc_row  = st.empty()

st.markdown('<p class="section-header">LIVE GRAPHS</p>',
            unsafe_allow_html=True)
ph_g1 = st.empty()
ph_g2 = st.empty()
ph_g3 = st.empty()
ph_g4 = st.empty()

ph_summary = st.empty()


# ─────────────────────────────────────────────
#  EXPORT BUILDER
# ─────────────────────────────────────────────
def build_export_zip(full_hist, summary, df_input_orig, scenario_nm):
    """
    Builds a ZIP in memory containing:
      1. simulation_data.csv      — every step, all inputs + all outputs
      2. summary_metrics.csv      — one-row trip summary
      3. graph1_speed_throttle_regen.png
      4. graph2_battery_consumption.png
      5. graph3_regen_detail.png
      6. graph4_range_estimation.png

    Returns bytes of the ZIP file ready for st.download_button.
    """
    h = full_hist
    s = summary

    # ── 1. Step-by-step simulation data CSV ──
    # Build cumulative columns
    vel_arr  = np.array(h['velocity'])
    en_arr   = np.array(h['energy_norm'])

    cum_dist_km  = np.cumsum(vel_arr / 3.6 * 0.1 / 1000)
    # Cumulative energy from SoC (consistent with summary calculation)
    soc_arr_exp  = np.array(h['soc'])
    soc_init_exp = float(summary.get('soc_init', soc_arr_exp[0]))
    soc_shifted_exp = np.concatenate([[soc_init_exp], soc_arr_exp[:-1]])
    soc_drops_exp   = np.maximum(soc_shifted_exp - soc_arr_exp, 0.0)
    cum_wh       = np.cumsum(soc_drops_exp / 100.0 * SCOOTER_BATTERY_WH)

    # Energy Wh consumed this step (for SoC-based approach)
    soc_arr     = np.array(h['soc'])
    soc_shifted = np.concatenate([[float(s.get('soc_init',
                   soc_arr[0]))], soc_arr[:-1]])
    energy_wh_step = np.maximum(soc_shifted - soc_arr, 0) / 100.0 * SCOOTER_BATTERY_WH

    # Time column
    steps_arr = np.array(h['step'])
    time_s    = steps_arr * 0.1

    # Merge input columns where available
    # df_input_orig has: step, time_s, throttle, slope, regen, ambient_temp, trip_type
    df_sim = pd.DataFrame({
        # ── Time ──
        'step'            : steps_arr,
        'time_s'          : np.round(time_s, 2),

        # ── Inputs (from uploaded CSV) ──
        'throttle_pct'    : np.round(h['throttle'], 3),
        'slope'           : np.round(h['slope'], 5),
        'regen'           : np.round(h['regen'], 3),
        'ambient_temp_C'  : (np.array(df_input_orig['ambient_temp'].values[:len(steps_arr)])
                             if 'ambient_temp' in df_input_orig.columns
                             else np.full(len(steps_arr), np.nan)),
        'trip_type'       : (np.array(df_input_orig['trip_type'].values[:len(steps_arr)])
                             if 'trip_type' in df_input_orig.columns
                             else np.zeros(len(steps_arr), dtype=int)),

        # ── Controller outputs ──
        'u_d_V'           : np.round(h['u_d'], 4),
        'u_q_V'           : np.round(h['u_q'], 4),
        'v_phase_V'       : np.round(h['v_phase'], 4),
        'duty_cycle_pct'  : np.round(np.array(h['duty_cycle']) * 100, 3),

        # ── Motor Performance outputs ──
        'i_d_A'           : np.round(h['i_d'], 4),
        'i_q_A'           : np.round(h['i_q'], 4),
        'motor_torque_Nm' : np.round(h['torque'], 4),
        'motor_rpm'       : np.round(h['rpm'], 2),
        'rotor_temp_C'    : np.round(h['pm_temp'], 4),
        'stator_temp_C'   : np.round(h['stator_temp'], 4),

        # ── Vehicle Dynamics outputs ──
        'velocity_kmh'    : np.round(h['velocity'], 4),
        'acceleration_ms2': np.round(h['accel'], 5),

        # ── Range Management outputs ──
        'soc_pct'         : np.round(h['soc'], 4),
        'remaining_km'    : np.round(h['remaining_km'], 4),
        'battery_temp_C'  : np.round(h['battery_temp_display'], 4),

        # ── Derived energy columns ──
        'energy_norm_Whkg': np.round(en_arr, 6),
        'energy_wh_step'  : np.round(energy_wh_step, 5),
        'cumulative_wh'   : np.round(cum_wh, 4),
        'cumulative_km'   : np.round(cum_dist_km, 5),
    })

    sim_csv_bytes = df_sim.to_csv(index=False).encode('utf-8')

    # ── 2. Summary metrics CSV ──
    regen_pct = (s['regen_recovered_wh'] /
                 max(s['energy_consumed_wh'], 0.001) * 100)

    df_summary = pd.DataFrame([{
        'scenario'                 : s['scenario_name'],
        'total_steps'              : s['total_steps'],
        'duration_s'               : round(s['duration_s'], 1),
        'duration_min'             : round(s['duration_s'] / 60, 2),
        'total_distance_km'        : round(s['total_distance_km'], 4),
        'avg_speed_kmh'            : round(s['avg_speed_kmh'], 2),
        'starting_soc_pct'         : soc_init,
        'final_soc_pct'            : round(s['soc_final'], 2),
        'soc_consumed_pct'         : round(s['soc_consumed_pct'], 2),
        'energy_consumed_wh'       : round(s['energy_consumed_wh'], 3),
        'regen_recovered_wh'       : round(s['regen_recovered_wh'], 3),
        'net_energy_wh'            : round(s['net_energy_wh'], 3),
        'regen_recovery_pct'       : round(regen_pct, 2),
        'avg_efficiency_wh_per_km' : round(s['avg_efficiency_wh_km'], 3),
        'peak_rotor_temp_C'        : round(s['peak_rotor_temp'], 2),
        'time_above_warn_80C_s'    : round(s['time_above_warn_s'], 1),
        'time_above_critical_100C_s': round(s['time_critical_s'], 1),
        'final_range_km'           : round(s['final_range_km'], 2),
        'thermal_status'           : ('CRITICAL' if s['time_critical_s'] > 0
                                      else 'WARNING' if s['time_above_warn_s'] > 0
                                      else 'NOMINAL'),
    }])

    summary_csv_bytes = df_summary.to_csv(index=False).encode('utf-8')

    # ── 3. Graph PNG exports ──
    # Generate all 4 graphs using the same chart functions
    g1 = make_speed_throttle_regen_chart(h)
    g2 = make_battery_consumption_chart(h)
    g3 = make_regen_detail_chart(h)
    g4 = make_range_estimation_chart(h)

    # Export as PNG bytes using plotly kaleido
    try:
        g1_png = g1.to_image(format='png', width=1400, height=500, scale=2)
        g2_png = g2.to_image(format='png', width=1400, height=500, scale=2)
        g3_png = g3.to_image(format='png', width=1400, height=500, scale=2)
        g4_png = g4.to_image(format='png', width=1400, height=500, scale=2)
        graphs_available = True
    except Exception:
        graphs_available = False

    # ── 4. Build ZIP ──
    zip_buffer = io.BytesIO()
    safe_name  = scenario_nm.replace(' ', '_').lower()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f'{safe_name}_simulation_data.csv',   sim_csv_bytes)
        zf.writestr(f'{safe_name}_summary_metrics.csv',   summary_csv_bytes)
        if graphs_available:
            zf.writestr(f'{safe_name}_graph1_speed_throttle_regen.png', g1_png)
            zf.writestr(f'{safe_name}_graph2_battery_consumption.png',  g2_png)
            zf.writestr(f'{safe_name}_graph3_regen_detail.png',          g3_png)
            zf.writestr(f'{safe_name}_graph4_range_estimation.png',      g4_png)
        else:
            # If kaleido not installed, add a note
            note = (
                "Graph PNG export requires the 'kaleido' package.\n"
                "Install it with: pip install kaleido\n"
                "The CSV data files are complete and unaffected."
            )
            zf.writestr('GRAPHS_NOTE.txt', note.encode('utf-8'))

    zip_buffer.seek(0)
    return zip_buffer.read(), graphs_available


# ─────────────────────────────────────────────
#  LIVE RENDER FUNCTION
# ─────────────────────────────────────────────
def render_live(step_idx, state, live_hist, alerts, total):
    pct = int((step_idx + 1) / total * 100)
    ph_progress.progress(pct,
        text=f"Running... {step_idx+1:,} / {total:,} steps ({pct}%)")

    ph_step.markdown(f"""
    <div style="text-align:center;margin-bottom:8px;">
        <span class="step-badge">
            STEP {step_idx+1:05d} &nbsp;|&nbsp;
            T = {(step_idx+1)*0.1:.1f}s &nbsp;|&nbsp;
            {scenario_name.upper()}
        </span>
    </div>""", unsafe_allow_html=True)

    ahtml = ""
    for atype, msg in alerts:
        if   atype == 'danger':  ahtml += f'<div class="alert-banner">{msg}</div>'
        elif atype == 'warning': ahtml += f'<div class="warn-banner">{msg}</div>'
        else:                    ahtml += f'<div class="ok-banner">{msg}</div>'
    ph_alerts.markdown(ahtml, unsafe_allow_html=True)

    pm_s  = ('danger'  if state['pm_temp'] >= TEMP_CRITICAL else
             'warning' if state['pm_temp'] >= TEMP_WARN     else 'normal')
    soc_s = ('danger'  if state['soc'] <= SOC_CRITICAL else
             'warning' if state['soc'] <= SOC_WARN      else 'good')

    with ph_metrics.container():
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        with c1: st.markdown(metric_card("VEHICLE SPEED",
                              f"{state['velocity']:.1f}", "km/h",
                              f"Accel: {state['accel']:+.2f} m/s2"),
                              unsafe_allow_html=True)
        with c2: st.markdown(metric_card("MOTOR RPM",
                              f"{state['rpm']:.0f}", "RPM",
                              f"Torque: {state['torque']:.1f} Nm"),
                              unsafe_allow_html=True)
        with c3: st.markdown(metric_card("ROTOR TEMP",
                              f"{state['pm_temp']:.1f}", "C",
                              f"Stator: {state['stator_temp']:.1f}C",
                              status=pm_s), unsafe_allow_html=True)
        with c4: st.markdown(metric_card("BATTERY SOC",
                              f"{state['soc']:.1f}", "%",
                              f"Range: {state['remaining_km']:.1f} km",
                              status=soc_s), unsafe_allow_html=True)
        with c5: st.markdown(metric_card("PHASE VOLTAGE",
                              f"{state['v_phase']:.1f}", "V",
                              f"u_d:{state['u_d']:.1f} u_q:{state['u_q']:.1f}"),
                              unsafe_allow_html=True)
        with c6: st.markdown(metric_card("DUTY CYCLE",
                              f"{state['duty_cycle']*100:.1f}", "%",
                              f"I_q: {state['i_q']:.1f} A"),
                              unsafe_allow_html=True)

    with ph_gauges.container():
        g1,g2,g3,g4,g5 = st.columns(5)
        with g1: st.plotly_chart(
            make_gauge(state['velocity'], "SPEED", 0, 80, "km/h"),
            use_container_width=True, key=f"lg_spd_{step_idx}")
        with g2: st.plotly_chart(
            make_gauge(state['rpm'], "MOTOR RPM", 0, 6000, "RPM"),
            use_container_width=True, key=f"lg_rpm_{step_idx}")
        with g3: st.plotly_chart(
            make_gauge(state['pm_temp'], "ROTOR TEMP", 0, 130, "C",
                       warn=TEMP_WARN, critical=TEMP_CRITICAL,
                       color='#ff6b35'),
            use_container_width=True, key=f"lg_tmp_{step_idx}")
        with g4: st.plotly_chart(
            make_gauge(state['soc'], "BATTERY SOC", 0, 100, "%",
                       warn=SOC_WARN, critical=SOC_CRITICAL,
                       color='#00ff88'),
            use_container_width=True, key=f"lg_soc_{step_idx}")
        with g5: st.plotly_chart(
            make_gauge(abs(state['torque']), "TORQUE", 0, 250, "Nm",
                       color='#ffd700'),
            use_container_width=True, key=f"lg_trq_{step_idx}")

    with ph_soc_row.container():
        rb1, rb2, rb3 = st.columns([3, 1, 1])
        with rb1: st.plotly_chart(
            make_soc_bar(state['soc']),
            use_container_width=True, key=f"sb_{step_idx}")
        with rb2: st.markdown(metric_card("REMAINING RANGE",
                               f"{state['remaining_km']:.1f}", "km",
                               f"At {state['velocity']:.0f} km/h"),
                               unsafe_allow_html=True)
        with rb3:
            e_mwh = abs(state['energy_norm']) * SCOOTER_MASS * 1000
            st.markdown(metric_card("ENERGY/STEP",
                         f"{e_mwh:.2f}", "mWh", "Scooter normalised"),
                         unsafe_allow_html=True)

    if len(live_hist['step']) > 5:
        ph_g1.plotly_chart(
            make_speed_throttle_regen_chart(live_hist),
            use_container_width=True, key=f"llg1_{step_idx}")
        ph_g2.plotly_chart(
            make_battery_consumption_chart(live_hist),
            use_container_width=True, key=f"llg2_{step_idx}")
        ph_g3.plotly_chart(
            make_regen_detail_chart(live_hist),
            use_container_width=True, key=f"llg3_{step_idx}")
        ph_g4.plotly_chart(
            make_range_estimation_chart(live_hist),
            use_container_width=True, key=f"llg4_{step_idx}")


# ─────────────────────────────────────────────
#  FINAL SUMMARY RENDER
# ─────────────────────────────────────────────
def render_final_summary(full_hist, summary, df_input_orig):
    s = summary
    h = full_hist
    regen_pct = (s['regen_recovered_wh'] /
                 max(s['energy_consumed_wh'], 0.001) * 100)

    with ph_summary.container():
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#1a2235;border:1px solid #00d4ff;
                    border-radius:12px;padding:20px 28px;margin-bottom:20px;
                    position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:2px;
                background:linear-gradient(90deg,transparent,
                #00d4ff,#00ff88,transparent);"></div>
            <div style="font-family:Rajdhani;font-size:1.4rem;font-weight:700;
                        color:#00d4ff;letter-spacing:2px;text-transform:uppercase;">
                TRIP COMPLETE — {s['scenario_name']}
            </div>
            <div style="color:#8899aa;font-size:0.8rem;margin-top:4px;letter-spacing:1px;">
                {s['total_steps']:,} steps &nbsp;|&nbsp;
                {s['duration_s']:.0f}s &nbsp;|&nbsp;
                {s['duration_s']/60:.1f} minutes simulated
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Summary cards
        st.markdown('<p class="section-header">TRIP SUMMARY</p>',
                    unsafe_allow_html=True)
        sm1,sm2,sm3,sm4,sm5,sm6 = st.columns(6)
        with sm1: st.markdown(metric_card("DISTANCE",
                               f"{s['total_distance_km']:.2f}", "km",
                               f"Avg: {s['avg_speed_kmh']:.1f} km/h"),
                               unsafe_allow_html=True)
        with sm2: st.markdown(metric_card("SOC USED",
                               f"{s['soc_consumed_pct']:.1f}", "%",
                               f"Final: {s['soc_final']:.1f}%",
                               status='warning' if s['soc_consumed_pct'] > 50 else 'normal'),
                               unsafe_allow_html=True)
        with sm3: st.markdown(metric_card("ENERGY USED",
                               f"{s['energy_consumed_wh']:.1f}", "Wh",
                               f"Eff: {s['avg_efficiency_wh_km']:.1f} Wh/km"),
                               unsafe_allow_html=True)
        with sm4: st.markdown(metric_card("REGEN RECOVERED",
                               f"{s['regen_recovered_wh']:.2f}", "Wh",
                               f"Net: {s['net_energy_wh']:.1f} Wh",
                               status='good'), unsafe_allow_html=True)
        with sm5:
            tp_s = ('danger'  if s['peak_rotor_temp'] >= TEMP_CRITICAL else
                    'warning' if s['peak_rotor_temp'] >= TEMP_WARN     else 'normal')
            st.markdown(metric_card("PEAK ROTOR TEMP",
                         f"{s['peak_rotor_temp']:.1f}", "C",
                         f">{TEMP_WARN:.0f}C: {s['time_above_warn_s']:.0f}s",
                         status=tp_s), unsafe_allow_html=True)
        with sm6: st.markdown(metric_card("FINAL RANGE",
                               f"{s['final_range_km']:.1f}", "km",
                               "Estimated remaining",
                               status=('danger'  if s['final_range_km'] < 5  else
                                       'warning' if s['final_range_km'] < 10 else 'good')),
                               unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Thermal alert
        if s['time_critical_s'] > 0:
            st.markdown(
                f'<div class="alert-banner">MOTOR THERMAL ALERT: Rotor exceeded '
                f'{TEMP_CRITICAL:.0f}C for {s["time_critical_s"]:.1f}s.</div>',
                unsafe_allow_html=True)
        elif s['time_above_warn_s'] > 0:
            st.markdown(
                f'<div class="warn-banner">THERMAL WARNING: Rotor above '
                f'{TEMP_WARN:.0f}C for {s["time_above_warn_s"]:.1f}s.</div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="ok-banner">THERMAL: Motor stayed within safe limits throughout.</div>',
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── EXPORT SECTION ──
        st.markdown('<p class="section-header">EXPORT RESULTS</p>',
                    unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#1a2235;border:1px solid #2a3a4a;
                    border-radius:10px;padding:16px 20px;margin-bottom:16px;">
            <div style="font-size:0.8rem;color:#8899aa;line-height:1.9;">
                <b style="color:#00d4ff;">ZIP contains:</b><br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">simulation_data.csv</b>
                — every step: all 7 inputs + 19 outputs + 4 derived energy columns<br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">summary_metrics.csv</b>
                — single-row trip summary (distance, energy, thermal, range)<br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">graph1_speed_throttle_regen.png</b>
                — Speed / Throttle / Regen chart<br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">graph2_battery_consumption.png</b>
                — Battery SoC &amp; Energy chart<br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">graph3_regen_detail.png</b>
                — Regenerative Braking detail chart<br>
                &nbsp;&nbsp;
                <b style="color:#e8f0fe;">graph4_range_estimation.png</b>
                — Range Estimation breakdown chart
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Build the ZIP
        zip_bytes, graphs_ok = build_export_zip(
            h, s, df_input_orig, s['scenario_name'])

        safe_name  = s['scenario_name'].replace(' ', '_').lower()
        zip_fname  = f"{safe_name}_digital_twin_results.zip"

        ec1, ec2, ec3 = st.columns([1, 2, 1])
        with ec2:
            st.download_button(
                label="⬇  Download All Results (ZIP)",
                data=zip_bytes,
                file_name=zip_fname,
                mime="application/zip",
                use_container_width=True,
                type="primary",
            )
            if not graphs_ok:
                st.caption(
                    "Graphs not included — install kaleido: `pip install kaleido`")
            else:
                st.caption(
                    f"ZIP includes simulation_data.csv, summary_metrics.csv "
                    f"and 4 graph PNGs  •  {len(h['step']):,} steps exported")

        st.markdown("<br>", unsafe_allow_html=True)

        # Full trip graphs
        st.markdown(
            '<p class="section-header">FULL TRIP — GRAPH 1: SPEED / THROTTLE / REGEN</p>',
            unsafe_allow_html=True)
        st.markdown("""<div style="color:#8899aa;font-size:0.78rem;margin-bottom:8px;">
            Orange filled = Throttle (input) &nbsp;|&nbsp;
            Green line = Speed (response) &nbsp;|&nbsp;
            Blue dotted = Regen (right axis)
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_speed_throttle_regen_chart(h),
                        use_container_width=True, key="fs_g1")

        st.markdown(
            '<p class="section-header">FULL TRIP — GRAPH 2: BATTERY CONSUMPTION</p>',
            unsafe_allow_html=True)
        st.markdown("""<div style="color:#8899aa;font-size:0.78rem;margin-bottom:8px;">
            Cyan filled = SoC (%) &nbsp;|&nbsp;
            Orange line = Energy per step (mWh, right axis)
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_battery_consumption_chart(h),
                        use_container_width=True, key="fs_g2")

        st.markdown(
            '<p class="section-header">FULL TRIP — GRAPH 3: REGENERATIVE BRAKING</p>',
            unsafe_allow_html=True)
        st.markdown("""<div style="color:#8899aa;font-size:0.78rem;margin-bottom:8px;">
            Green filled = Regen signal &nbsp;|&nbsp;
            Yellow = i_q current (negative = regen) &nbsp;|&nbsp;
            Dashed = Cumulative energy recovered (right axis)
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_regen_detail_chart(h),
                        use_container_width=True, key="fs_g3")

        st.markdown(
            '<p class="section-header">FULL TRIP — GRAPH 4: RANGE ESTIMATION BREAKDOWN</p>',
            unsafe_allow_html=True)
        st.markdown("""<div style="color:#8899aa;font-size:0.78rem;margin-bottom:8px;">
            Cyan filled = Remaining range (km) &nbsp;|&nbsp;
            Yellow = Slope (%, right axis) &nbsp;|&nbsp;
            Orange dotted = Energy rate (Wh/km, right axis)
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(make_range_estimation_chart(h),
                        use_container_width=True, key="fs_g4")

        # Interpretation
        st.markdown('<p class="section-header">INTERPRETATION</p>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#1a2235;border:1px solid #2a3a4a;
                    border-radius:10px;padding:20px 24px;
                    font-size:0.85rem;color:#8899aa;line-height:2.2;">
            <div style="color:#00d4ff;font-family:Rajdhani;font-size:0.8rem;
                        letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;">
                Key Findings — {s['scenario_name']}
            </div>
            <div>Distance covered &nbsp;&nbsp;&nbsp;&nbsp;:
                <span style="color:#e8f0fe;">{s['total_distance_km']:.2f} km</span>
                in {s['duration_s']:.0f}s at avg {s['avg_speed_kmh']:.1f} km/h
            </div>
            <div>Battery consumed &nbsp;&nbsp;&nbsp;:
                <span style="color:#e8f0fe;">{s['soc_consumed_pct']:.1f}%</span>
                SoC — {s['energy_consumed_wh']:.1f} Wh used
            </div>
            <div>Regen recovered &nbsp;&nbsp;&nbsp;&nbsp;:
                <span style="color:#00ff88;">{s['regen_recovered_wh']:.2f} Wh</span>
                ({regen_pct:.1f}% returned to battery)
            </div>
            <div>Net efficiency &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;:
                <span style="color:#e8f0fe;">{s['avg_efficiency_wh_km']:.1f} Wh/km</span>
            </div>
            <div>Peak thermal load &nbsp;&nbsp;&nbsp;:
                <span style="color:{'#ff3366' if s['peak_rotor_temp'] >= TEMP_CRITICAL
                                    else '#ff6b35' if s['peak_rotor_temp'] >= TEMP_WARN
                                    else '#00ff88'};">
                    {s['peak_rotor_temp']:.1f}C rotor temperature
                </span>
            </div>
            <div>Remaining range &nbsp;&nbsp;&nbsp;&nbsp;:
                <span style="color:#44ddff;">{s['final_range_km']:.1f} km</span>
                estimated at end of scenario
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align:center;color:#8899aa;font-size:0.8rem;
                    letter-spacing:1px;margin-top:16px;">
            Upload a different scenario CSV and click Run Simulation to compare results.
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SHOW PREVIOUS RESULTS (if already ran)
# ─────────────────────────────────────────────
if st.session_state.get('sim_complete'):
    ph_progress.progress(100, text="Simulation complete")
    render_live(
        total_steps - 1,
        st.session_state.last_state,
        st.session_state.live_history,
        [('ok', 'Simulation complete — see full analysis below')],
        total_steps
    )
    render_final_summary(
        st.session_state.full_history,
        st.session_state.summary,
        st.session_state.df_input_orig,
    )
    st.stop()

# ─────────────────────────────────────────────
#  WAIT FOR RUN BUTTON
# ─────────────────────────────────────────────
if not run_btn:
    ph_progress.info("Click **Run Simulation** to start.")
    st.stop()

# ─────────────────────────────────────────────
#  RUN SIMULATION
# ─────────────────────────────────────────────
first_ambient = float(df_input['ambient_temp'].iloc[0])
state         = init_state(models, first_ambient, soc_init)

# Full history — all steps kept for final graphs and export
full_history = {k: [] for k in [
    'step', 'throttle', 'slope', 'regen',
    'u_d', 'u_q', 'v_phase', 'duty_cycle',
    'i_d', 'i_q', 'torque', 'rpm',
    'pm_temp', 'stator_temp',
    'velocity', 'accel',
    'soc', 'remaining_km',
    'energy_norm', 'battery_temp_display',
]}

# Live history — rolling window for fast live charts
live_history = init_history()

for step_idx, row in df_input.iterrows():
    throttle  = float(row['throttle'])
    slope     = float(row['slope'])
    regen     = float(row['regen'])
    ambient   = float(row['ambient_temp'])
    trip_type = int(row['trip_type'])

    state  = run_dt_step(models, state, throttle, slope,
                         ambient, trip_type, regen)
    alerts = compute_alerts(state)

    # Append to full history
    full_history['step'].append(step_idx)
    full_history['throttle'].append(throttle)
    full_history['slope'].append(slope)
    full_history['regen'].append(regen)
    for k in ['u_d', 'u_q', 'v_phase', 'duty_cycle',
              'i_d', 'i_q', 'torque', 'rpm',
              'pm_temp', 'stator_temp',
              'velocity', 'accel',
              'soc', 'remaining_km',
              'energy_norm', 'battery_temp_display']:
        full_history[k].append(state.get(k, 0.0))

    # Append to live history (rolling window)
    live_history = append_history(live_history, step_idx, state)

    # Refresh live UI every N steps
    if step_idx % refresh_every == 0 or step_idx == total_steps - 1:
        render_live(step_idx, state, live_history, alerts, total_steps)
        if run_delay > 0:
            time.sleep(run_delay)

# ─────────────────────────────────────────────
#  COMPUTE FINAL SUMMARY
# ─────────────────────────────────────────────
h       = full_history
soc_arr = np.array(h['soc'])
vel_arr = np.array(h['velocity'])
pm_arr  = np.array(h['pm_temp'])
rg_arr  = np.array(h['regen'])
en_arr  = np.array(h['energy_norm'])

total_dist  = float(np.sum(vel_arr / 3.6 * 0.1 / 1000))
soc_used    = float(soc_init - soc_arr[-1])

# Energy from SoC (correct — avoids energy_norm unit issues)
soc_arr_shifted = np.concatenate([[float(soc_init)], soc_arr[:-1]])
soc_drops       = np.maximum(soc_arr_shifted - soc_arr, 0.0)
soc_gains       = np.maximum(soc_arr - soc_arr_shifted, 0.0)
energy_wh_steps = soc_drops / 100.0 * SCOOTER_BATTERY_WH
regen_wh_arr    = soc_gains / 100.0 * SCOOTER_BATTERY_WH

energy_wh   = float(np.sum(energy_wh_steps))
regen_wh    = float(np.sum(regen_wh_arr[rg_arr > 0]))
peak_temp   = float(np.max(pm_arr))
t_warn      = int(np.sum(pm_arr >= TEMP_WARN))
t_crit      = int(np.sum(pm_arr >= TEMP_CRITICAL))
avg_spd     = float(np.mean(vel_arr[vel_arr > 0.5])) if np.any(vel_arr > 0.5) else 0.0
final_range = float(h['remaining_km'][-1])
avg_eff     = energy_wh / max(total_dist, 0.001)

summary = {
    'scenario_name'       : scenario_name,
    'total_steps'         : total_steps,
    'duration_s'          : total_steps * 0.1,
    'total_distance_km'   : total_dist,
    'soc_consumed_pct'    : soc_used,
    'soc_final'           : float(soc_arr[-1]),
    'energy_consumed_wh'  : energy_wh,
    'regen_recovered_wh'  : float(regen_wh),
    'net_energy_wh'       : energy_wh - float(regen_wh),
    'avg_efficiency_wh_km': avg_eff,
    'peak_rotor_temp'     : peak_temp,
    'time_above_warn_s'   : t_warn * 0.1,
    'time_critical_s'     : t_crit * 0.1,
    'avg_speed_kmh'       : avg_spd,
    'final_range_km'      : final_range,
    'soc_init'            : soc_init,
}

# Cache for persistence — also cache original input df for export
st.session_state.sim_complete  = True
st.session_state.last_state    = state
st.session_state.full_history  = full_history
st.session_state.live_history  = live_history
st.session_state.summary       = summary
st.session_state.df_input_orig = df_input.copy()

ph_progress.progress(100, text="Simulation complete")
render_final_summary(full_history, summary, df_input)
