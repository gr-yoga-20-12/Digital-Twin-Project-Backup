"""
charts.py — All chart, gauge, and visualisation functions
===========================================================
Design tokens updated to match styles.py premium aesthetic.
All function signatures and return values are UNCHANGED —
app.py and sensor_broker.py can import these without modification.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────
#  SHARED DESIGN TOKENS (match styles.py)
# ─────────────────────────────────────────────
_TRANSPARENT   = 'rgba(0,0,0,0)'
_BG_CARD       = '#0e1928'
_GRID_COLOR    = '#172233'
_TICK_COLOR    = '#4a6a82'
_TICK_FONT     = dict(size=9, color=_TICK_COLOR, family='DM Mono')
_TITLE_FONT    = dict(size=11, color='#6a8fa8', family='Syne')
_LEGEND_FONT   = dict(size=9,  color='#6a8fa8', family='DM Mono')

# Accent palette
_CYAN          = '#00d4ff'
_GREEN         = '#00f5a0'
_AMBER         = '#ffc94d'
_RED           = '#ff4560'
_GOLD          = '#ffd700'
_ORANGE        = '#ff7043'


def _base_layout(height=180, margin=None):
    m = margin or dict(l=48, r=16, t=30, b=36)
    return dict(
        height=height,
        margin=m,
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        showlegend=False,
        font=dict(color='#ddeeff', family='DM Mono'),
    )


# ─────────────────────────────────────────────
#  GAUGE  — premium semicircle with threshold bands
# ─────────────────────────────────────────────
def make_gauge(value, title, min_val, max_val, unit,
               warn=None, critical=None, color=_CYAN):
    """
    Animated semicircle gauge with optional warn/critical thresholds.
    Signature unchanged — warn/critical/color all optional kwargs.
    """
    # ── Needle / bar colour ──
    if critical and value >= critical:
        bar_color = _RED
    elif warn and value >= warn:
        bar_color = _AMBER
    else:
        bar_color = color

    # ── Background step bands ──
    if warn and critical:
        steps = [
            {'range': [min_val, warn],     'color': '#0e1928'},
            {'range': [warn, critical],    'color': '#14202e'},
            {'range': [critical, max_val], 'color': '#1c1014'},
        ]
    elif warn:
        steps = [
            {'range': [min_val, warn],     'color': '#0e1928'},
            {'range': [warn, max_val],     'color': '#14202e'},
        ]
    else:
        steps = [{'range': [min_val, max_val], 'color': '#0e1928'}]

    # ── Critical threshold line ──
    threshold = None
    if critical:
        threshold = {
            'line': {'color': _RED, 'width': 2},
            'thickness': 0.78,
            'value': critical,
        }
    elif warn:
        threshold = {
            'line': {'color': _AMBER, 'width': 2},
            'thickness': 0.78,
            'value': warn,
        }

    # ── Gauge pct for arc fill width ──
    pct = (value - min_val) / max(max_val - min_val, 1e-6)
    bar_thickness = 0.28

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={
            'suffix': f' {unit}',
            'font': {'size': 20, 'color': bar_color, 'family': 'Syne'},
            'valueformat': '.1f',
        },
        title={
            'text': f'<b>{title}</b>',
            'font': {'size': 11, 'color': '#6a8fa8', 'family': 'Syne'},
        },
        gauge={
            'axis': {
                'range': [min_val, max_val],
                'tickcolor': _TICK_COLOR,
                'tickfont': {'size': 8, 'color': _TICK_COLOR, 'family': 'DM Mono'},
                'nticks': 5,
                'tickwidth': 1,
            },
            'bar': {
                'color': bar_color,
                'thickness': bar_thickness,
                'line': {'color': 'rgba(0,0,0,0)', 'width': 0},
            },
            'bgcolor': _TRANSPARENT,
            'borderwidth': 1,
            'bordercolor': '#172233',
            'steps': steps,
            'threshold': threshold,
            'shape': 'angular',
        },
    ))

    # Subtle glow ring annotation matching bar colour
    glow_alpha = 0.15
    r, g, b = (
        (255, 69,  96)  if bar_color == _RED   else
        (255, 201, 77)  if bar_color == _AMBER  else
        (0,  213, 255)  if bar_color == _CYAN   else
        (0,  245, 160)  if bar_color == _GREEN  else
        (255, 215,  0)  if bar_color == _GOLD   else
        (0,  213, 255)
    )

    fig.update_layout(
        height=195,
        margin=dict(l=24, r=24, t=44, b=10),
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        font=dict(color='#ddeeff'),
    )
    return fig


# ─────────────────────────────────────────────
#  SIMPLE LINE CHART
# ─────────────────────────────────────────────
def make_line(history, key, title, unit, color=_CYAN,
              warn_line=None, crit_line=None, fill=True):
    """Single-signal live history line chart. Signature unchanged."""
    fig = go.Figure()
    x, y = history['step'], history[key]

    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color=color, width=2),
        fill='tozeroy' if fill else 'none',
        fillcolor=color.rstrip(')') + ',0.10)' if fill and color.startswith('rgb') else
                  color + '1a' if fill else None,
        name=title,
    ))
    if warn_line:
        fig.add_hline(y=warn_line, line_dash='dash', line_color=_AMBER,
                      line_width=1, annotation_text='WARN',
                      annotation_font_color=_AMBER, annotation_font_size=9)
    if crit_line:
        fig.add_hline(y=crit_line, line_dash='dash', line_color=_RED,
                      line_width=1, annotation_text='CRIT',
                      annotation_font_color=_RED, annotation_font_size=9)

    fig.update_layout(
        **_base_layout(),
        title=dict(text=f'{title} ({unit})', font=_TITLE_FONT),
        xaxis=dict(showgrid=False, color=_TICK_COLOR,
                   tickfont=_TICK_FONT, title='Step'),
        yaxis=dict(showgrid=True, gridcolor=_GRID_COLOR,
                   color=_TICK_COLOR, tickfont=_TICK_FONT),
    )
    return fig


# ─────────────────────────────────────────────
#  SOC PROGRESS BAR
# ─────────────────────────────────────────────
def make_soc_bar(soc, soc_warn=25.0, soc_critical=10.0):
    """Horizontal battery SoC progress bar. Signature unchanged."""
    color = (_RED   if soc < soc_critical else
             _AMBER if soc < soc_warn     else
             _CYAN  if soc < 60           else _GREEN)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[soc], y=[''],
        orientation='h',
        marker=dict(color=color, line_width=0),
        text=[f'{soc:.1f}%'],
        textposition='inside',
        textfont=dict(size=13, color='#ddeeff', family='Syne'),
        hoverinfo='skip',
    ))
    fig.add_trace(go.Bar(
        x=[100 - soc], y=[''],
        orientation='h',
        marker=dict(color='#0e1928', line_width=0),
        showlegend=False,
        hoverinfo='skip',
    ))
    fig.update_layout(
        height=52, barmode='stack',
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        showlegend=False,
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# ─────────────────────────────────────────────
#  METRIC CARD HTML
# ─────────────────────────────────────────────
def metric_card(label, value, unit, sub='', status='normal'):
    """
    Returns HTML string for a styled metric card.
    Uses CSS classes defined in styles.py — unchanged interface.
    """
    cls_map = {'normal': '', 'warning': 'warning', 'danger': 'danger', 'good': 'good'}
    cls = cls_map.get(status, '')
    return f"""
    <div class="metric-card {cls}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}<span class="metric-unit">{unit}</span></div>
        <div class="metric-sub">{sub}</div>
    </div>"""


# ─────────────────────────────────────────────
#  FLOW DIAGRAM HTML
# ─────────────────────────────────────────────
def flow_diagram_html():
    """Returns HTML for the 4-model feedback loop diagram. Unchanged."""
    def box(title, algo, io):
        return f"""
        <div class="flow-box active">
            <div style="color:#00d4ff;font-size:0.88rem;font-weight:700;
                        font-family:'Syne',sans-serif;">{title}</div>
            <div style="color:#6a8fa8;font-size:0.68rem;margin-top:2px;
                        font-family:'DM Mono',monospace;">{algo}</div>
            <div style="color:#ddeeff;font-size:0.7rem;margin-top:6px;
                        font-family:'DM Mono',monospace;">{io}</div>
        </div>"""
    arrow = ('<div style="text-align:center;color:#00d4ff;'
             'font-size:1.4rem;margin-top:18px;">→</div>')
    feedback = """
    <div style="text-align:center;margin-top:8px;color:#6a8fa8;
                font-size:0.7rem;letter-spacing:0.08em;
                font-family:'DM Mono',monospace;">
        Feedback: i_d, i_q, RPM, T_pm → Controller next step &nbsp;|&nbsp;
        v, torque, SoC → Range next step
    </div>"""
    return (box("CONTROLLER", "XGBoost",    "throttle → u_d, u_q"),
            arrow,
            box("MOTOR",      "LSTM (x50)", "u_d, u_q → i, torque, RPM, T"),
            arrow,
            box("DYNAMICS",   "XGBoost",    "throttle, slope → v, a"),
            arrow,
            box("RANGE",      "XGBoost",    "v, torque, T → SoC, km"),
            feedback)


# ══════════════════════════════════════════════
#  LIVE / FULL-TRIP CHARTS
# ══════════════════════════════════════════════

def _chart_layout(height=290, title_text='', legend=True):
    """Shared layout for the four multi-trace charts."""
    layout = dict(
        height=height,
        margin=dict(l=54, r=64, t=42, b=44),
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        font=dict(color='#ddeeff', family='DM Mono'),
        title=dict(
            text=title_text,
            font=dict(size=12, color=_CYAN, family='Syne'),
            x=0,
            xanchor='left',
        ),
    )
    if legend:
        layout['legend'] = dict(
            orientation='h', y=1.12,
            font=_LEGEND_FONT,
            bgcolor='rgba(0,0,0,0)',
        )
    else:
        layout['showlegend'] = False
    return layout


def _axis_style(secondary=False, title='', color=_TICK_COLOR, grid=True):
    d = dict(
        title=dict(text=title, font=dict(size=9, color=color, family='DM Mono')),
        tickfont=dict(size=8, color=color, family='DM Mono'),
        color=color,
        gridcolor=_GRID_COLOR if grid else 'rgba(0,0,0,0)',
        showgrid=grid,
        zeroline=False,
    )
    return d


def make_speed_throttle_regen_chart(history):
    """
    Graph 1 — Speed / Throttle / Regen Braking.
    Signature unchanged; returns Plotly Figure.
    """
    steps = history['step']
    fig   = make_subplots(specs=[[{"secondary_y": True}]])

    # Throttle — filled amber area
    fig.add_trace(go.Scatter(
        x=steps, y=history['throttle'],
        mode='lines', name='Throttle (%)',
        line=dict(color=_AMBER, width=1.2),
        fill='tozeroy', fillcolor='rgba(255,201,77,0.15)',
    ), secondary_y=False)

    # Speed — bright green line (primary signal)
    fig.add_trace(go.Scatter(
        x=steps, y=history['velocity'],
        mode='lines', name='Speed (km/h)',
        line=dict(color=_GREEN, width=2.5),
    ), secondary_y=False)

    # Regen — cyan dotted fill on right axis
    fig.add_trace(go.Scatter(
        x=steps, y=history['regen'],
        mode='lines', name='Regen',
        line=dict(color=_CYAN, width=1.5, dash='dot'),
        fill='tozeroy', fillcolor='rgba(0,212,255,0.12)',
    ), secondary_y=True)

    fig.update_layout(**_chart_layout(title_text='Speed  ·  Throttle  ·  Regen Braking'))
    fig.update_yaxes(**_axis_style(title='km/h  |  %'), secondary_y=False)
    fig.update_yaxes(**_axis_style(title='Regen (0–1)', color=_CYAN, grid=False),
                     range=[0, 1.25], secondary_y=True)
    fig.update_xaxes(**_axis_style(title='Step', grid=False))
    return fig


def make_battery_consumption_chart(history):
    """
    Graph 2 — Battery SoC & Energy Consumption.
    Signature unchanged.
    """
    steps     = history['step']
    energy_wh = [abs(e) * 90.0 * 1000 for e in history['energy_norm']]  # mWh

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # SoC — cyan filled area
    fig.add_trace(go.Scatter(
        x=steps, y=history['soc'],
        mode='lines', name='Battery SoC (%)',
        line=dict(color=_CYAN, width=2.5),
        fill='tozeroy', fillcolor='rgba(0,212,255,0.10)',
    ), secondary_y=False)

    # Energy/step — amber line
    fig.add_trace(go.Scatter(
        x=steps, y=energy_wh,
        mode='lines', name='Energy/step (mWh)',
        line=dict(color=_AMBER, width=1.5),
    ), secondary_y=True)

    fig.update_layout(**_chart_layout(title_text='Battery SoC  ·  Energy Consumption'))
    fig.update_yaxes(**_axis_style(title='SoC (%)'), range=[0, 105], secondary_y=False)
    fig.update_yaxes(**_axis_style(title='Energy/step (mWh)', color=_AMBER, grid=False),
                     secondary_y=True)
    fig.update_xaxes(**_axis_style(title='Step', grid=False))
    return fig


def make_regen_detail_chart(history):
    """
    Graph 3 — Regenerative Braking Detail.
    Signature unchanged.
    """
    steps = history['step']

    regen_energy_mwh = []
    cum = 0.0
    for r, e in zip(history['regen'], history['energy_norm']):
        if r > 0 and e < 0:
            cum += abs(e) * 90.0 * 1000
        regen_energy_mwh.append(cum)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Regen signal — green filled area
    fig.add_trace(go.Scatter(
        x=steps, y=[r * 100 for r in history['regen']],
        mode='lines', name='Regen Signal (%)',
        line=dict(color=_GREEN, width=1.2),
        fill='tozeroy', fillcolor='rgba(0,245,160,0.12)',
    ), secondary_y=False)

    # i_q current — gold line
    fig.add_trace(go.Scatter(
        x=steps, y=history['i_q'],
        mode='lines', name='i_q Current (A)',
        line=dict(color=_GOLD, width=1.5),
    ), secondary_y=False)

    # Cumulative regen energy — light cyan dashed on right axis
    fig.add_trace(go.Scatter(
        x=steps, y=regen_energy_mwh,
        mode='lines', name='Cumulative Regen (mWh)',
        line=dict(color='#88ffdd', width=2, dash='dash'),
    ), secondary_y=True)

    fig.update_layout(**_chart_layout(title_text='Regenerative Braking Detail'))
    fig.update_yaxes(**_axis_style(title='Regen (%)  |  i_q (A)'), secondary_y=False)
    fig.update_yaxes(**_axis_style(title='Cumulative Regen (mWh)', color='#88ffdd', grid=False),
                     secondary_y=True)
    fig.update_xaxes(**_axis_style(title='Step', grid=False))
    return fig


def make_range_estimation_chart(history):
    """
    Graph 4 — Range Estimation — Slope & Energy Rate Drivers.
    Signature unchanged.
    """
    steps     = history['step']
    slope_pct = [s * 100 for s in history['slope']]

    energy_wh_per_km = []
    for v, e in zip(history['velocity'], history['energy_norm']):
        if v > 1.0:
            steps_per_km = 1000 / (v / 3.6 * 0.1)
            wh_per_km    = abs(e) * 90.0 * steps_per_km
            energy_wh_per_km.append(float(np.clip(wh_per_km, 0, 80)))
        else:
            energy_wh_per_km.append(0.0)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Remaining range — primary cyan line
    fig.add_trace(go.Scatter(
        x=steps, y=history['remaining_km'],
        mode='lines', name='Range Left (km)',
        line=dict(color='#44ddff', width=2.5),
        fill='tozeroy', fillcolor='rgba(68,221,255,0.09)',
    ), secondary_y=False)

    # Slope — gold filled
    fig.add_trace(go.Scatter(
        x=steps, y=slope_pct,
        mode='lines', name='Slope (%)',
        line=dict(color=_GOLD, width=1),
        fill='tozeroy', fillcolor='rgba(255,215,0,0.08)',
    ), secondary_y=True)

    # Energy rate — orange dotted
    fig.add_trace(go.Scatter(
        x=steps, y=energy_wh_per_km,
        mode='lines', name='Energy Rate (Wh/km)',
        line=dict(color=_ORANGE, width=1.5, dash='dot'),
    ), secondary_y=True)

    max_rem = max(history['remaining_km']) if history['remaining_km'] else 1
    fig.update_layout(**_chart_layout(title_text='Range Estimation  ·  Slope & Energy Rate Drivers'))
    fig.update_yaxes(**_axis_style(title='Remaining Range (km)'),
                     range=[0, max_rem * 1.15 + 1], secondary_y=False)
    fig.update_yaxes(**_axis_style(title='Slope (%)  |  Energy (Wh/km)', color=_GOLD, grid=False),
                     secondary_y=True)
    fig.update_xaxes(**_axis_style(title='Step', grid=False))
    return fig