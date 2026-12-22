"""
Full Realistic E-Scooter Ride Generator
=========================================
Generates a single CSV covering a complete, realistic e-scooter
trip through multiple real-world conditions — in sequence.

WHY THIS IS BETTER THAN INDIVIDUAL SCENARIOS:
  Individual scenarios (aggressive only, hill only etc.) are useful
  for stress-testing specific models. But they are NOT realistic.
  A real rider goes through MULTIPLE phases in one trip:
    - Cold start from parking
    - Urban stop-go traffic
    - Open road cruise
    - Hill climb with descent
    - Aggressive sections (overtaking, burst acceleration)
    - Final approach with lower throttle

  The LSTM models (seq=150 for Dynamics, seq=200 for Range) are
  designed specifically to capture HOW conditions CHANGE over time.
  A single-scenario CSV never lets the LSTM see a transition.
  A full-ride CSV exercises exactly what the models were trained for.

RIDE STRUCTURE (total = TOTAL_STEPS):
  Phase 1 — Cold Start        (5%):  gentle throttle, flat, warming up
  Phase 2 — Urban Stop-Go     (20%): traffic pattern, frequent stops
  Phase 3 — Open Road Cruise  (20%): sustained moderate throttle
  Phase 4 — Hill Climb        (15%): rising slope, high throttle
  Phase 5 — Hill Descent      (10%): negative slope, regen braking
  Phase 6 — Aggressive Burst  (15%): full throttle bursts, hard braking
  Phase 7 — Urban Return      (10%): slow, stop-go, low throttle
  Phase 8 — Final Approach    (5%):  very gentle, approaching destination

All transitions between phases are SMOOTHED using linear interpolation
so the LSTM sees realistic gradual changes, not abrupt jumps.

Output: synthetic_inputs/full_realistic_ride_inputs.csv

Change TOTAL_STEPS for longer or shorter trips.
  5,000 steps = 8.3 min
  10,000 steps = 16.7 min  (default)
  36,000 steps = 60 min (1 hour full ride)
  72,000 steps = 2 hours
"""

import numpy as np
import pandas as pd
import os

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
TOTAL_STEPS  = 36000         # change freely — all phases scale automatically
DT           = 0.1           # seconds per step (10Hz)
OUTPUT_FILE  = "synthetic_inputs/full_realistic_ride_inputs.csv"
SEED         = 2024

# ─────────────────────────────────────────────
#  BOX-MULLER GAUSSIAN GENERATOR
# ─────────────────────────────────────────────
def box_muller_normal(n, seed=None):
    rng = np.random.default_rng(seed)
    U1  = rng.uniform(1e-10, 1.0, n)
    U2  = rng.uniform(0.0,   1.0, n)
    return np.sqrt(-2.0 * np.log(U1)) * np.cos(2.0 * np.pi * U2)

def ar1_walk(gaussian_noise, memory=0.95, amplitude=1.0):
    noise = np.zeros(len(gaussian_noise))
    for t in range(1, len(noise)):
        noise[t] = memory * noise[t - 1] + amplitude * gaussian_noise[t]
    return noise

def smooth_transition(arr, window=50):
    """Smooths sharp phase boundaries using a rolling average."""
    from numpy.lib.stride_tricks import sliding_window_view
    result = arr.copy().astype(float)
    half_w = window // 2
    for i in range(half_w, len(arr) - half_w):
        result[i] = arr[max(0,i-half_w):i+half_w+1].mean()
    return result

# ─────────────────────────────────────────────
#  PHASE DEFINITIONS (fractions of TOTAL_STEPS)
# ─────────────────────────────────────────────
PHASES = [
    # (name,              fraction, throttle_base, slope_base, ambient_base, trip_type)
    ('Cold Start',         0.05,    20.0,   0.00,  28.0, 0),
    ('Urban Stop-Go',      0.20,    40.0,   0.00,  30.0, 0),
    ('Open Road Cruise',   0.20,    68.0,   0.01,  32.0, 0),
    ('Hill Climb',         0.15,    80.0,   0.12,  31.0, 0),
    ('Hill Descent',       0.10,    15.0,  -0.08,  30.0, 0),
    ('Aggressive Burst',   0.15,    88.0,   0.00,  35.0, 0),
    ('Urban Return',       0.10,    35.0,   0.00,  33.0, 0),
    ('Final Approach',     0.05,    18.0,   0.00,  32.0, 0),
]

assert abs(sum(p[1] for p in PHASES) - 1.0) < 0.001, "Phase fractions must sum to 1.0"

# ─────────────────────────────────────────────
#  BUILD BASE SIGNALS PER PHASE
# ─────────────────────────────────────────────
print("Generating Full Realistic E-Scooter Ride...")
print(f"  Total steps : {TOTAL_STEPS:,} ({TOTAL_STEPS*DT:.0f}s = {TOTAL_STEPS*DT/60:.1f} min)")
print()

np.random.seed(SEED)
t_total = np.arange(TOTAL_STEPS)

# Allocate phase boundaries
phase_starts = []
cursor = 0
for ph in PHASES:
    phase_starts.append(cursor)
    cursor += max(1, int(TOTAL_STEPS * ph[1]))
# Adjust last phase to exactly fill TOTAL_STEPS
if cursor < TOTAL_STEPS:
    # add remainder to last phase
    pass

base_throttle  = np.zeros(TOTAL_STEPS)
base_slope     = np.zeros(TOTAL_STEPS)
base_ambient   = np.zeros(TOTAL_STEPS)
base_trip_type = np.zeros(TOTAL_STEPS, dtype=int)

for idx, (name, frac, thr, slp, amb, ttype) in enumerate(PHASES):
    start = phase_starts[idx]
    end   = phase_starts[idx + 1] if idx + 1 < len(PHASES) else TOTAL_STEPS
    n     = end - start
    local_t = np.arange(n)

    # Phase-specific throttle pattern
    if name == 'Cold Start':
        # Very gentle ramp from 0
        base_throttle[start:end] = np.linspace(0, thr, n)

    elif name == 'Urban Stop-Go':
        # Traffic light cycle
        cycle = max(20, int(n * 0.08))
        for i in range(n):
            p = (i % cycle) / cycle
            if   p < 0.35: base_throttle[start+i] = (p/0.35) * thr
            elif p < 0.55: base_throttle[start+i] = thr
            elif p < 0.75: base_throttle[start+i] = thr * (1 - (p-0.55)/0.20)
            else:          base_throttle[start+i] = 0.0

    elif name == 'Open Road Cruise':
        # Smooth ramp then hold with gentle variation
        base_throttle[start:start+int(n*0.15)] = np.linspace(
            base_throttle[start-1] if start > 0 else 0, thr,
            int(n*0.15))
        base_throttle[start+int(n*0.15):end] = (
            thr + np.sin(local_t[int(n*0.15):] / max(1, n*0.10)) * 4.0)

    elif name == 'Hill Climb':
        # Sustained high throttle — holding against gravity
        base_throttle[start:end] = thr + np.sin(local_t / max(1, n*0.15)) * 5.0

    elif name == 'Hill Descent':
        # Very low throttle, mostly regen
        base_throttle[start:end] = np.linspace(thr, 5.0, n)

    elif name == 'Aggressive Burst':
        # Hard burst-brake cycles
        cycle = max(15, int(n * 0.06))
        for i in range(n):
            p = (i % cycle) / cycle
            if   p < 0.08: base_throttle[start+i] = (p/0.08) * 95.0
            elif p < 0.55: base_throttle[start+i] = 92.0
            elif p < 0.70: base_throttle[start+i] = 92.0 * (1-(p-0.55)/0.15)
            elif p < 0.90: base_throttle[start+i] = 0.0
            else:          base_throttle[start+i] = 5.0

    elif name == 'Urban Return':
        # Same as urban but slightly slower pace (rider more cautious)
        cycle = max(20, int(n * 0.10))
        for i in range(n):
            p = (i % cycle) / cycle
            if   p < 0.35: base_throttle[start+i] = (p/0.35) * thr
            elif p < 0.55: base_throttle[start+i] = thr
            elif p < 0.75: base_throttle[start+i] = thr * (1-(p-0.55)/0.20)
            else:          base_throttle[start+i] = 0.0

    elif name == 'Final Approach':
        # Tapering off to stop
        base_throttle[start:end] = np.linspace(thr, 0.0, n)

    # Slope profile per phase
    if name == 'Hill Climb':
        base_slope[start:end] = np.linspace(0.02, slp, n)
    elif name == 'Hill Descent':
        base_slope[start:end] = np.linspace(0.0, slp, n)
    else:
        # Flat with very small noise variation
        base_slope[start:end] = slp

    # Ambient temperature — rises through day
    base_ambient[start:end] = amb
    base_trip_type[start:end] = ttype

    print(f"  Phase {idx+1}: {name:<22} steps {start:>6}-{end:>6} "
          f"({n:>5} steps = {n*DT/60:.1f} min)  thr={thr:.0f}%  slope={slp:+.2f}")

# ─────────────────────────────────────────────
#  ADD AR(1) NOISE TO ALL SIGNALS
# ─────────────────────────────────────────────
print()
print("  Adding Box-Muller correlated noise...")

# Throttle noise — amplitude and memory vary by phase
Z_thr   = box_muller_normal(TOTAL_STEPS, seed=SEED)
noise_t = ar1_walk(Z_thr, memory=0.90, amplitude=10.0)
throttle = np.clip(base_throttle + noise_t, 0, 100)

# Slope noise — very slow drift
Z_slp    = box_muller_normal(TOTAL_STEPS, seed=SEED+1)
noise_s  = ar1_walk(Z_slp, memory=0.9985, amplitude=0.001)
slope    = np.clip(base_slope + noise_s, -0.20, 0.20)

# Ambient temp noise — very slow
Z_tmp    = box_muller_normal(TOTAL_STEPS, seed=SEED+2)
noise_a  = ar1_walk(Z_tmp, memory=0.9999, amplitude=0.04)
# Add realistic warming trend through the day
day_trend    = np.linspace(0, 4.0, TOTAL_STEPS)   # +4C over full ride
ambient_temp = np.clip(base_ambient + noise_a + day_trend, 15.0, 45.0)

# ─────────────────────────────────────────────
#  SMOOTH PHASE TRANSITIONS
# ─────────────────────────────────────────────
# Smooth throttle at each phase boundary to avoid abrupt jumps
transition_window = min(100, TOTAL_STEPS // 100)
for start in phase_starts[1:]:
    lo = max(0, start - transition_window)
    hi = min(TOTAL_STEPS, start + transition_window)
    throttle[lo:hi] = smooth_transition(throttle[lo:hi],
                                         window=transition_window)

# ─────────────────────────────────────────────
#  REGEN — auto-apply when throttle drops
# ─────────────────────────────────────────────
# Threshold varies by phase — aggressive has harder braking
regen = np.zeros(TOTAL_STEPS)
for idx, (name, frac, *_) in enumerate(PHASES):
    start = phase_starts[idx]
    end   = phase_starts[idx+1] if idx+1 < len(PHASES) else TOTAL_STEPS
    thr_phase = 10.0 if name == 'Aggressive Burst' else 5.0
    regen_val = 0.5
    for i in range(start, end):
        if throttle[i] < thr_phase:
            regen[i] = regen_val
        # Hill Descent: stronger regen
        if name == 'Hill Descent' and slope[i] < -0.03:
            regen[i] = 0.5

# ─────────────────────────────────────────────
#  ASSEMBLE
# ─────────────────────────────────────────────
df = pd.DataFrame({
    'step'        : t_total,
    'time_s'      : np.round(t_total * DT, 2),
    'throttle'    : np.round(throttle, 2),
    'slope'       : np.round(slope, 5),
    'regen'       : np.round(regen, 2),
    'ambient_temp': np.round(ambient_temp, 2),
    'trip_type'   : base_trip_type,
})

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# ─────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────
print()
print(f"  Output: {OUTPUT_FILE}")
print(f"  Rows  : {len(df):,}")
print()
print("  Full signal statistics:")
print(f"  {'Signal':<20} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
print(f"  {'-'*56}")
for col in ['throttle', 'slope', 'regen', 'ambient_temp']:
    print(f"  {col:<20} {df[col].min():>8.3f} {df[col].max():>8.3f} "
          f"{df[col].mean():>8.3f} {df[col].std():>8.3f}")

print()
print("  Phase summary:")
for idx, (name, frac, thr, slp, amb, tt) in enumerate(PHASES):
    start = phase_starts[idx]
    end   = phase_starts[idx+1] if idx+1 < len(PHASES) else TOTAL_STEPS
    phase_df = df.iloc[start:end]
    print(f"    {name:<22}: "
          f"throttle={phase_df['throttle'].mean():.0f}% avg  "
          f"slope={phase_df['slope'].mean():+.3f}  "
          f"regen={phase_df['regen'].mean():.2f}")

print()
print("  This CSV exercises ALL 4 models under realistic transitions:")
print("  - Motor LSTM: sees thermal buildup across 8 distinct load phases")
print("  - Dynamics LSTM: sees velocity changes across all terrain types")
print("  - Range LSTM: sees SoC drain pattern across full realistic trip")
print("  - Controller: sees full range of throttle demands")
print()
print("  Done. Upload to dashboard and run simulation.")
