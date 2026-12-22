"""
Rural to Highway to Rural — Ride Generator
=================================================
Generates a 60-minute ride specifically designed to stress-test 
thermal saturation and sustained battery drain in the Digital Twin.
"""

import numpy as np
import pandas as pd
import os

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
TOTAL_STEPS  = 36000         # 60 minutes at 10Hz
DT           = 0.1           # seconds per step
OUTPUT_FILE  = "synthetic_inputs/rural_highway_commute.csv"
SEED         = 42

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

def smooth_transition(arr, window=100):
    from numpy.lib.stride_tricks import sliding_window_view
    result = arr.copy().astype(float)
    half_w = window // 2
    for i in range(half_w, len(arr) - half_w):
        result[i] = arr[max(0,i-half_w):i+half_w+1].mean()
    return result

# ─────────────────────────────────────────────
#  PHASE DEFINITIONS (Rural -> Highway -> Rural)
# ─────────────────────────────────────────────
PHASES = [
    # (name, fraction, throttle_base, slope_base, ambient_base, trip_type)
    ('Rural Departure',  0.20,  60.0,   0.01,  25.0, 0), # 12 mins
    ('Highway On-Ramp',  0.05,  80.0,   0.02,  25.5, 0), # 3 mins
    ('Highway Cruise',   0.45,  98.0,   0.00,  26.0, 0), # 27 mins (Sustained!)
    ('Highway Off-Ramp', 0.05,  50.0,  -0.02,  26.5, 0), # 3 mins
    ('Rural Return',     0.20,  55.0,   0.01,  27.0, 0), # 12 mins
    ('Final Approach',   0.05,  15.0,   0.00,  27.0, 0), # 3 mins
]

# ─────────────────────────────────────────────
#  BUILD BASE SIGNALS PER PHASE
# ─────────────────────────────────────────────
print("Generating Rural-Highway-Rural Commute...")
print(f"  Total time: {TOTAL_STEPS*DT/60:.1f} minutes\n")

t_total = np.arange(TOTAL_STEPS)
phase_starts = []
cursor = 0
for ph in PHASES:
    phase_starts.append(cursor)
    cursor += int(TOTAL_STEPS * ph[1])
phase_starts.append(TOTAL_STEPS) # cap it

base_throttle  = np.zeros(TOTAL_STEPS)
base_slope     = np.zeros(TOTAL_STEPS)
base_ambient   = np.zeros(TOTAL_STEPS)
base_trip_type = np.zeros(TOTAL_STEPS, dtype=int)

for idx, (name, frac, thr, slp, amb, ttype) in enumerate(PHASES):
    start = phase_starts[idx]
    end   = phase_starts[idx + 1]
    n     = end - start
    local_t = np.arange(n)

    if name == 'Rural Departure' or name == 'Rural Return':
        # Smooth, rolling throttle between 40% and 80%, rarely dropping to 0
        base_throttle[start:end] = thr + np.sin(local_t / (n*0.05)) * 15.0
        
    elif name == 'Highway On-Ramp':
        # Linear acceleration to highway speeds
        prev_thr = base_throttle[start-1] if start > 0 else 40.0
        base_throttle[start:end] = np.linspace(prev_thr, 95.0, n)
        
    elif name == 'Highway Cruise':
        # Pinned throttle, tiny variations
        base_throttle[start:end] = thr + np.sin(local_t / (n*0.1)) * 2.0
        
    elif name == 'Highway Off-Ramp':
        # Coasting down
        prev_thr = base_throttle[start-1]
        base_throttle[start:end] = np.linspace(prev_thr, thr, n)
        
    elif name == 'Final Approach':
        # Taper to complete stop
        prev_thr = base_throttle[start-1]
        base_throttle[start:end] = np.linspace(prev_thr, 0.0, n)

    base_slope[start:end] = slp
    base_ambient[start:end] = amb
    base_trip_type[start:end] = ttype
    
    print(f"  Phase {idx+1}: {name:<18} ({n*DT/60:>4.1f} min) | Avg Throttle: {thr:.0f}%")

# ─────────────────────────────────────────────
#  ADD AR(1) NOISE TO ALL SIGNALS
# ─────────────────────────────────────────────
print("\n  Adding Box-Muller correlated noise...")

# Throttle noise
Z_thr   = box_muller_normal(TOTAL_STEPS, seed=SEED)
noise_t = ar1_walk(Z_thr, memory=0.92, amplitude=5.0) 
throttle = np.clip(base_throttle + noise_t, 0, 100)

# Slope noise (very slow drift)
Z_slp    = box_muller_normal(TOTAL_STEPS, seed=SEED+1)
noise_s  = ar1_walk(Z_slp, memory=0.998, amplitude=0.001)
slope    = np.clip(base_slope + noise_s, -0.10, 0.10)

# Ambient temp (slow rise)
day_trend = np.linspace(0, 2.0, TOTAL_STEPS) 
ambient_temp = np.clip(base_ambient + day_trend, 15.0, 45.0)

# Smooth transitions
for start in phase_starts[1:-1]:
    lo, hi = max(0, start - 150), min(TOTAL_STEPS, start + 150)
    throttle[lo:hi] = smooth_transition(throttle[lo:hi], window=100)

# ─────────────────────────────────────────────
#  REGEN BRAKING LOGIC
# ─────────────────────────────────────────────
# Only apply brakes when throttle drops significantly (rare on highway/rural)
regen = np.zeros(TOTAL_STEPS)
for i in range(TOTAL_STEPS):
    if throttle[i] < 10.0:
        regen[i] = 0.5  # Heavy regen at near-zero throttle
    elif i > 0 and (throttle[i-1] - throttle[i]) > 15.0:
        regen[i] = 0.2  # Light regen if rolling off throttle quickly

# ─────────────────────────────────────────────
#  ASSEMBLE & SAVE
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
print(f"\n  Saved successfully to: {OUTPUT_FILE}")