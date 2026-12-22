"""
styles.py — All CSS for E-Scooter Digital Shadow Dashboard
============================================================
Font strategy  : Syne (display/headings) + DM Mono (body) + Space Mono (code)
Color strategy : Deep navy base, cyan/green/amber/red accents
All original CSS class names preserved — charts.py and app.py depend on them.
"""

DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ═══════════════════════════════════════════
   DESIGN TOKENS
═══════════════════════════════════════════ */
:root {
    --bg-base:        #070c14;
    --bg-secondary:   #0b1220;
    --bg-card:        #0e1928;
    --bg-card-hover:  #111f30;
    --bg-panel:       #090f1a;

    --border-dim:     #172233;
    --border-mid:     #1e3047;
    --border-accent:  rgba(0,212,255,0.35);

    --cyan:           #00d4ff;
    --cyan-soft:      rgba(0,212,255,0.55);
    --cyan-dim:       rgba(0,212,255,0.12);
    --green:          #00f5a0;
    --green-dim:      rgba(0,245,160,0.12);
    --amber:          #ffc94d;
    --amber-dim:      rgba(255,201,77,0.12);
    --red:            #ff4560;
    --red-dim:        rgba(255,69,96,0.10);
    --gold:           #ffd700;

    --text-primary:   #ddeeff;
    --text-secondary: #6a8fa8;
    --text-dim:       #304558;

    --font-display:   'Syne', sans-serif;
    --font-body:      'DM Mono', monospace;
    --font-code:      'Space Mono', monospace;

    --radius-xs:  4px;
    --radius-sm:  8px;
    --radius-md:  12px;
    --radius-lg:  18px;

    --shadow-card: 0 2px 16px rgba(0,0,0,0.45), 0 0 0 1px var(--border-dim);
    --glow-cyan:   0 0 18px rgba(0,212,255,0.14);
    --glow-green:  0 0 18px rgba(0,245,160,0.14);
}

/* ═══════════════════════════════════════════
   GLOBAL RESETS
═══════════════════════════════════════════ */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-base) !important;
    font-family: var(--font-body) !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] {
    background: var(--bg-panel) !important;
    border-right: 1px solid var(--border-dim) !important;
}

.main .block-container {
    padding: 0 2.2rem 3rem 2.2rem !important;
    max-width: 100% !important;
}

/* ═══════════════════════════════════════════
   HEADER  (.dt-header  .dt-title  .dt-subtitle  .dt-status)
   — names kept for app.py compatibility
═══════════════════════════════════════════ */
.dt-header {
    background: linear-gradient(150deg, #080f1e 0%, #0c1828 60%, #070d1a 100%);
    border-bottom: 1px solid var(--border-dim);
    border-radius: 0 0 var(--radius-lg) var(--radius-lg);
    padding: 28px 36px 22px;
    margin: -1rem -2.2rem 2rem -2.2rem;
    position: relative;
    overflow: hidden;
}
.dt-header::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg,
        transparent 0%, var(--cyan) 30%, var(--green) 70%, transparent 100%);
}
.dt-header::after {
    content: '';
    position: absolute; top: -80px; right: -80px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(0,212,255,0.055) 0%, transparent 65%);
    border-radius: 50%;
    pointer-events: none;
}

.dt-title {
    font-family: var(--font-display) !important;
    font-size: 2.05rem !important;
    font-weight: 800 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.01em !important;
    margin: 0 0 5px 0 !important;
    line-height: 1.1 !important;
}
.dt-title-accent { color: var(--cyan); }

.dt-subtitle {
    font-family: var(--font-code) !important;
    font-size: 0.65rem !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    margin: 0 !important;
}

/* live status pill — replaces old .dt-status span */
.dt-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(0,245,160,0.07);
    border: 1px solid rgba(0,245,160,0.22);
    border-radius: 999px;
    padding: 6px 16px;
    font-family: var(--font-code);
    font-size: 0.68rem;
    color: var(--green);
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.dt-status::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--green);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--green);
    animation: live-dot 2s ease-in-out infinite;
}
@keyframes live-dot {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px var(--green); }
    50%       { opacity: 0.45; box-shadow: 0 0 14px var(--green); }
}

/* ═══════════════════════════════════════════
   METRIC CARDS  (.metric-card  .metric-label  .metric-value
                  .metric-unit  .metric-sub)
   — used by charts.py metric_card() and app.py
═══════════════════════════════════════════ */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-dim);
    border-radius: var(--radius-md);
    padding: 16px 18px 14px;
    position: relative;
    overflow: hidden;
    height: 100%;
    transition: border-color 0.22s, box-shadow 0.22s;
}
.metric-card:hover {
    border-color: var(--border-accent);
    box-shadow: var(--glow-cyan);
}
/* top shimmer line */
.metric-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--cyan-soft), transparent);
    opacity: 0.5;
}
/* left status bar */
.metric-card::after {
    content: '';
    position: absolute; top: 0; left: 0; bottom: 0; width: 3px;
    background: var(--cyan);
    border-radius: var(--radius-xs) 0 0 var(--radius-xs);
}
.metric-card.warning::after { background: var(--amber); }
.metric-card.danger::after  { background: var(--red);   }
.metric-card.good::after    { background: var(--green);  }

.metric-label {
    font-family: var(--font-code);
    font-size: 0.58rem;
    letter-spacing: 0.22em;
    color: var(--text-dim);
    text-transform: uppercase;
    margin: 0 0 9px 0;
}
.metric-value {
    font-family: var(--font-display);
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
}
.metric-card.warning .metric-value { color: var(--amber); }
.metric-card.danger  .metric-value { color: var(--red);   }
.metric-card.good    .metric-value { color: var(--green);  }

.metric-unit {
    font-family: var(--font-body);
    font-size: 0.72rem;
    color: var(--text-secondary);
    margin-left: 4px;
    font-weight: 300;
}
.metric-sub {
    font-family: var(--font-body);
    font-size: 0.65rem;
    color: var(--text-secondary);
    margin-top: 8px;
    letter-spacing: 0.04em;
}

/* ═══════════════════════════════════════════
   SECTION HEADERS  (.section-header)
═══════════════════════════════════════════ */
.section-header {
    font-family: var(--font-display);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--cyan);
    margin: 28px 0 14px 0;
    padding: 0;
    border: none;
    display: flex;
    align-items: center;
    gap: 12px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border-mid), transparent);
}

/* ═══════════════════════════════════════════
   ALERT BANNERS  (.alert-banner  .warn-banner  .ok-banner)
═══════════════════════════════════════════ */
.alert-banner,
.warn-banner,
.ok-banner {
    border-radius: var(--radius-sm);
    padding: 11px 18px;
    font-family: var(--font-code);
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 6px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.alert-banner {
    background: var(--red-dim);
    border: 1px solid rgba(255,69,96,0.28);
    color: var(--red);
    animation: alert-pulse 1.6s ease-in-out infinite;
}
@keyframes alert-pulse {
    0%, 100% { box-shadow: none; }
    50%       { box-shadow: 0 0 16px rgba(255,69,96,0.18); }
}
.warn-banner {
    background: var(--amber-dim);
    border: 1px solid rgba(255,201,77,0.25);
    color: var(--amber);
}
.ok-banner {
    background: var(--green-dim);
    border: 1px solid rgba(0,245,160,0.2);
    color: var(--green);
}

/* ═══════════════════════════════════════════
   STEP BADGE  (.step-badge)
═══════════════════════════════════════════ */
.step-badge {
    background: var(--bg-card);
    border: 1px solid var(--cyan);
    border-radius: var(--radius-sm);
    padding: 7px 16px;
    font-family: var(--font-code);
    color: var(--cyan);
    font-size: 0.88rem;
    display: inline-block;
}

/* ═══════════════════════════════════════════
   FLOW DIAGRAM  (.flow-box  .flow-box.active)
═══════════════════════════════════════════ */
.flow-box {
    background: var(--bg-card);
    border: 1px solid var(--border-dim);
    border-radius: var(--radius-sm);
    padding: 10px;
    text-align: center;
    font-family: var(--font-body);
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
}
.flow-box.active {
    border-color: var(--cyan);
    color: var(--cyan);
}

/* ═══════════════════════════════════════════
   LIVE INPUT BOX  (.live-input-box  .live-val)
═══════════════════════════════════════════ */
.live-input-box {
    background: var(--bg-card);
    padding: 12px 16px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border-dim);
    margin-bottom: 8px;
}
.live-val {
    font-family: var(--font-display);
    font-size: 1.1rem;
    font-weight: 700;
}

/* ═══════════════════════════════════════════
   SUMMARY CARD  (.summary-card  .summary-title
                  .summary-val  .summary-label)
═══════════════════════════════════════════ */
.summary-card {
    background: var(--bg-card);
    border: 1px solid var(--border-accent);
    border-radius: var(--radius-md);
    padding: 20px 24px;
    margin: 8px 0;
}
.summary-title {
    font-family: var(--font-display);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border-dim);
    padding-bottom: 8px;
}
.summary-val {
    font-family: var(--font-display);
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-primary);
}
.summary-label {
    font-family: var(--font-code);
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    color: var(--text-secondary);
    text-transform: uppercase;
    margin-top: 4px;
}

/* ═══════════════════════════════════════════
   SIDEBAR HELPERS  (used in app.py inline HTML)
═══════════════════════════════════════════ */
.sb-section-title {
    font-family: var(--font-display);
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--cyan);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border-dim);
    padding-bottom: 8px;
    margin-bottom: 12px;
}
.sb-step {
    font-family: var(--font-body);
    font-size: 0.72rem;
    color: var(--text-secondary);
    line-height: 2.0;
    letter-spacing: 0.04em;
}
.sb-step b { color: var(--green); font-weight: 500; }
.sb-code {
    font-family: var(--font-code);
    font-size: 0.65rem;
    color: var(--cyan);
    background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.14);
    border-radius: var(--radius-xs);
    padding: 3px 8px;
    display: inline-block;
    margin: 2px 0;
}
.sb-warn {
    font-family: var(--font-code);
    font-size: 0.66rem;
    color: var(--amber);
    background: rgba(255,201,77,0.05);
    border: 1px solid rgba(255,201,77,0.18);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
    margin-top: 8px;
    line-height: 1.8;
}
.sb-model-row {
    font-family: var(--font-body);
    font-size: 0.7rem;
    color: var(--text-secondary);
    line-height: 1.9;
}
.sb-model-row b { color: var(--text-primary); }
.sb-model-row .arrow { color: var(--text-dim); margin: 0 3px; }
.sb-green-note {
    font-family: var(--font-code);
    font-size: 0.65rem;
    color: var(--green);
    background: rgba(0,245,160,0.05);
    border-radius: var(--radius-sm);
    padding: 8px 10px;
    margin-top: 10px;
    line-height: 1.9;
}
.sb-divider { border: none; border-top: 1px solid var(--border-dim); margin: 18px 0; }

/* ═══════════════════════════════════════════
   SCENARIO INFO CARDS
═══════════════════════════════════════════ */
.si-card {
    background: var(--bg-card);
    border: 1px solid var(--border-dim);
    border-radius: var(--radius-md);
    padding: 14px 16px;
    text-align: center;
    transition: border-color 0.2s;
}
.si-card:hover { border-color: var(--border-mid); }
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
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--cyan);
}
.si-unit {
    font-family: var(--font-body);
    font-size: 0.65rem;
    color: var(--text-secondary);
    margin-left: 3px;
}
.si-sub {
    font-family: var(--font-code);
    font-size: 0.58rem;
    color: var(--text-dim);
    margin-top: 5px;
    letter-spacing: 0.06em;
}

/* ═══════════════════════════════════════════
   TRIP COMPLETE BANNER
═══════════════════════════════════════════ */
.trip-complete-banner {
    background: linear-gradient(140deg, #091a30 0%, #0c2236 100%);
    border: 1px solid rgba(0,212,255,0.22);
    border-radius: var(--radius-lg);
    padding: 22px 30px;
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
}
.trip-complete-banner::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--cyan), var(--green), transparent);
}
.trip-complete-title {
    font-family: var(--font-display);
    font-size: 1.45rem;
    font-weight: 800;
    color: var(--cyan);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin: 0 0 6px 0;
}
.trip-complete-meta {
    font-family: var(--font-code);
    font-size: 0.68rem;
    color: var(--text-secondary);
    letter-spacing: 0.1em;
}

/* ═══════════════════════════════════════════
   WAITING SCREEN
═══════════════════════════════════════════ */
.wait-box {
    background: var(--bg-card);
    border: 1px solid rgba(255,201,77,0.22);
    border-radius: var(--radius-lg);
    padding: 60px 48px;
    text-align: center;
    margin-top: 40px;
    position: relative;
    overflow: hidden;
}
.wait-box::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--amber), transparent);
}
.wait-icon {
    font-size: 2.8rem;
    margin-bottom: 20px;
    animation: float-icon 3s ease-in-out infinite;
}
@keyframes float-icon {
    0%, 100% { transform: translateY(0); }
    50%       { transform: translateY(-8px); }
}
.wait-title {
    font-family: var(--font-display);
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--amber);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 16px;
}
.wait-body {
    font-family: var(--font-body);
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 2.4;
}

/* ═══════════════════════════════════════════
   PROGRESS BAR OVERRIDE
═══════════════════════════════════════════ */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--cyan), var(--green)) !important;
    border-radius: 4px !important;
}
.stProgress > div > div > div {
    background: var(--bg-card) !important;
    border-radius: 4px !important;
    border: 1px solid var(--border-dim) !important;
}

/* ═══════════════════════════════════════════
   DOWNLOAD BUTTON
═══════════════════════════════════════════ */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(0,212,255,0.12), rgba(0,245,160,0.08)) !important;
    border: 1px solid rgba(0,212,255,0.32) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-display) !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    border-radius: var(--radius-md) !important;
    padding: 14px 24px !important;
    transition: all 0.22s !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(0,212,255,0.22), rgba(0,245,160,0.16)) !important;
    border-color: var(--cyan) !important;
    box-shadow: var(--glow-cyan) !important;
    transform: translateY(-1px) !important;
}

/* ═══════════════════════════════════════════
   STREAMLIT INFO / ALERT BOXES
═══════════════════════════════════════════ */
.stAlert {
    background: var(--bg-card) !important;
    border-color: var(--border-dim) !important;
    border-radius: var(--radius-md) !important;
    font-family: var(--font-body) !important;
    font-size: 0.78rem !important;
    color: var(--text-secondary) !important;
}

/* ═══════════════════════════════════════════
   PLOTLY CHART WRAPPER
═══════════════════════════════════════════ */
[data-testid="stPlotlyChart"] {
    border-radius: var(--radius-md) !important;
    overflow: hidden;
}

/* ═══════════════════════════════════════════
   SCROLLBAR
═══════════════════════════════════════════ */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border-dim); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-dim); }

/* ═══════════════════════════════════════════
   HIDE STREAMLIT CHROME
═══════════════════════════════════════════ */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
</style>
"""


def inject_css():
    """Call once at the top of any Streamlit page."""
    import streamlit as st
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)