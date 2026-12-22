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

# Inject the full CSS from styles.py (fonts, cards, banners, etc.)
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
<div class="dt-header">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">
        <div>
            <p class="dt-title">
                E-Scooter
                <span class="dt-title-accent">Digital Shadow</span>
            </p>
            <p class="dt-subtitle">
                ⚡ &nbsp; Live Monitoring &nbsp;·&nbsp; Broker-Driven &nbsp;·&nbsp; Unity + Dashboard in Sync
            </p>
        </div>
        <div style="text-align:right;">
            <span class="dt-status">Dashboard Online</span>
            <p style="font-family:'DM Mono',monospace;font-size:0.6rem;
                      color:#304558;letter-spacing:0.14em;text-transform:uppercase;
                      margin:6px 0 0 0;text-align:right;">
                Reads from sensor_broker.py
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SIDEBAR — broker instructions + model info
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
        <span style="color:#304558;">└</span> throttle <span class="arrow">→</span> u_d, u_q<br><br>
        <b>Motor</b> — LSTM <span style="color:#304558;font-size:0.64rem;">(seq=50)</span><br>
        <span style="color:#304558;">└</span> u_d, u_q <span class="arrow">→</span> i, torque, RPM, T<br><br>
        <b>Dynamics</b> — LSTM <span style="color:#304558;font-size:0.64rem;">(seq=150)</span><br>
        <span style="color:#304558;">└</span> 15 s history <span class="arrow">→</span> velocity, accel<br><br>
        <b>Range</b> — LSTM <span style="color:#304558;font-size:0.64rem;">(seq=200)</span><br>
        <span style="color:#304558;">└</span> 20 s history <span class="arrow">→</span> SoC, remaining km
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
            <code style="font-family:'Space Mono',monospace;font-size:0.78rem;
                         color:#00d4ff;background:rgba(0,212,255,0.07);
                         border:1px solid rgba(0,212,255,0.15);border-radius:6px;
                         padding:4px 14px;display:inline-block;margin-top:8px;">
                python sensor_broker.py your_scenario.csv
            </code><br><br>
            <span style="color:#304558;font-size:0.72rem;letter-spacing:0.1em;">
                This dashboard will automatically update once the broker starts.
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    time.sleep(1)
    st.rerun()

# ─────────────────────────────────────────────
#  SCENARIO INFO BAR (from broker state)
# ─────────────────────────────────────────────
scenario_name = broker_state.get("scenario_name", "Unknown Scenario")
total_steps   = broker_state.get("total_steps", 0)
soc_init      = broker_state.get("soc_init", 80.0)
current_step  = broker_state.get("current_step", 0)
sim_complete  = broker_state.get("sim_complete", False)
elapsed       = broker_state.get("elapsed_s", current_step * 0.1)
data_src      = broker_state.get("data_source", "csv")


def _si_card(label, value, unit="", sub=""):
    return f"""
    <div class="si-card">
        <div class="si-label">{label}</div>
        <div class="si-value">{value}<span class="si-unit">{unit}</span></div>
        <div class="si-sub">{sub}</div>
    </div>"""


i1, i2, i3, i4, i5 = st.columns(5)
with i1: st.markdown(_si_card("Scenario",    scenario_name[:16], sub="Live"),           unsafe_allow_html=True)
with i2: st.markdown(_si_card("Progress",    f"{current_step:,}", "steps", f"of {total_steps:,} total"), unsafe_allow_html=True)
with i3: st.markdown(_si_card("Starting SOC", f"{soc_init:.0f}", "%", "From broker"),   unsafe_allow_html=True)
with i4: st.markdown(_si_card("Elapsed",     f"{elapsed:.1f}", "s", f"{elapsed/60:.1f} min"), unsafe_allow_html=True)
with i5: st.markdown(_si_card("Data Source", data_src.upper(), sub="CSV / ESP32"),      unsafe_allow_html=True)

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
            text=f"Running…  {current_step:,} / {total_steps:,} steps ({pct}%)")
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
    ahtml += (f'<div class="alert-banner">'
              f'🔴 &nbsp; CRITICAL: Rotor temp {pm_temp:.1f} °C — reduce throttle immediately'
              f'</div>')
elif pm_temp >= TEMP_WARN:
    ahtml += (f'<div class="warn-banner">'
              f'⚠️ &nbsp; WARNING: Rotor temp {pm_temp:.1f} °C — approaching thermal limit'
              f'</div>')

if soc <= SOC_CRITICAL:
    ahtml += (f'<div class="alert-banner">'
              f'🔴 &nbsp; BATTERY CRITICAL: {soc:.1f}% — {rem_km:.1f} km left'
              f'</div>')
elif soc <= SOC_WARN:
    ahtml += (f'<div class="warn-banner">'
              f'⚠️ &nbsp; LOW BATTERY: {soc:.1f}% — {rem_km:.1f} km remaining'
              f'</div>')

if not ahtml:
    ahtml = (f'<div class="ok-banner">'
             f'✓ &nbsp; All systems nominal — {rem_km:.1f} km range remaining'
             f'</div>')

st.markdown(ahtml, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  READ ALL BROKER VALUES
#  (previously also fed the removed Live Telemetry row;
#   kept here unchanged so gauges, SOC bar and summary still work)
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

# ─────────────────────────────────────────────
#  GAUGES
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">Live Gauges</p>', unsafe_allow_html=True)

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
#  Built from broker's rolling history in shared_state.json
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">Live Graphs</p>', unsafe_allow_html=True)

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
                {s.get("total_steps", 0):,} steps &nbsp;·&nbsp;
                {s.get("duration_s", 0):.0f} s &nbsp;·&nbsp;
                {s.get("duration_s", 0) / 60:.1f} minutes simulated
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<p class="section-header">Trip Summary</p>', unsafe_allow_html=True)

        sm1, sm2, sm3, sm4, sm5, sm6 = st.columns(6)
        with sm1: st.markdown(metric_card("DISTANCE",
                               f"{s.get('total_distance_km', 0):.2f}", "km",
                               f"Avg: {s.get('avg_speed_kmh', 0):.1f} km/h"),
                               unsafe_allow_html=True)
        with sm2: st.markdown(metric_card("SOC USED",
                               f"{s.get('soc_consumed_pct', 0):.1f}", "%",
                               f"Final: {s.get('soc_final', 0):.1f}%",
                               status="warning" if s.get("soc_consumed_pct", 0) > 50 else "normal"),
                               unsafe_allow_html=True)
        with sm3: st.markdown(metric_card("ENERGY USED",
                               f"{s.get('energy_consumed_wh', 0):.1f}", "Wh",
                               f"Eff: {s.get('avg_efficiency_wh_km', 0):.1f} Wh/km"),
                               unsafe_allow_html=True)
        with sm4: st.markdown(metric_card("REGEN RECOVERED",
                               f"{s.get('regen_recovered_wh', 0):.2f}", "Wh",
                               f"Net: {s.get('net_energy_wh', 0):.1f} Wh",
                               status="good"), unsafe_allow_html=True)
        with sm5:
            pk   = s.get("peak_rotor_temp", 0)
            tp_s = ("danger"  if pk >= TEMP_CRITICAL else
                    "warning" if pk >= TEMP_WARN     else "normal")
            st.markdown(metric_card("PEAK ROTOR TEMP",
                         f"{pk:.1f}", "°C",
                         f">{TEMP_WARN:.0f} °C: {s.get('time_above_warn_s', 0):.0f} s",
                         status=tp_s), unsafe_allow_html=True)
        with sm6: st.markdown(metric_card("FINAL RANGE",
                               f"{s.get('final_range_km', 0):.1f}", "km",
                               "Estimated remaining",
                               status=("danger"  if s.get("final_range_km", 0) < 5  else
                                       "warning" if s.get("final_range_km", 0) < 10 else "good")),
                               unsafe_allow_html=True)

        # ── EXPORT ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-header">Export Results</p>', unsafe_allow_html=True)

        # Build export ZIP from broker's full_history and summary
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

        # Full trip graphs from broker's full_history
        st.markdown('<p class="section-header">Full Trip Graphs</p>', unsafe_allow_html=True)
        st.plotly_chart(make_speed_throttle_regen_chart(full_history),
                        use_container_width=True, key="fs_g1")
        st.plotly_chart(make_battery_consumption_chart(full_history),
                        use_container_width=True, key="fs_g2")
        st.plotly_chart(make_regen_detail_chart(full_history),
                        use_container_width=True, key="fs_g3")
        st.plotly_chart(make_range_estimation_chart(full_history),
                        use_container_width=True, key="fs_g4")

# ─────────────────────────────────────────────
#  AUTO-REFRESH every 1 second (matches broker sync rate)
#  Only refresh while simulation is running
# ─────────────────────────────────────────────
if not sim_complete:
    time.sleep(1.0)
    st.rerun()