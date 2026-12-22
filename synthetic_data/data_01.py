"""
Synthetic Input Generator — Scenario 3: Aggressive Rider (v2)
==============================================================
Redesigned throttle shape:
  Phase 1 — Warm-up   (~15%): gradual ramp from low → moderate throttle
  Phase 2 — Aggressive (~60%): sustained HIGH throttle (75–100%) with slow,
                                realistic undulations (not spiky noise)
  Phase 3 — Cool-down (~25%): gradual descent back to low throttle

Key fix: AR(1) noise amplitude drastically reduced + high memory so
throttle drifts smoothly rather than spiking up/down every step.
"""

import numpy as np
import pandas as pd
import os

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
TOTAL_STEPS  = 500
DT           = 0.1
OUTPUT_FILE  = "synthetic_inputs/aggressive_rider_inputs_v2.csv"
SEED         = 77

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def box_muller_normal(n, seed=None):
    rng = np.random.default_rng(seed)
    U1  = rng.uniform(1e-10, 1.0, n)
    U2  = rng.uniform(0.0,   1.0, n)
    return np.sqrt(-2.0 * np.log(U1)) * np.cos(2.0 * np.pi * U2)

def ar1_walk(gaussian_noise, memory=0.98, amplitude=1.0):
    """High memory = slow, smooth drift. Low amplitude = small deviation."""
    noise = np.zeros(len(gaussian_noise))
    for t in range(1, len(noise)):
        noise[t] = memory * noise[t - 1] + amplitude * gaussian_noise[t]
    return noise

def smooth_ramp(start, end, n):
    """Smooth S-curve ramp using cosine interpolation."""
    x = np.linspace(0, np.pi, n)
    alpha = (1 - np.cos(x)) / 2          # 0 → 1 smoothly
    return start + (end - start) * alpha

# ─────────────────────────────────────────────
#  PHASE BOUNDARIES
# ─────────────────────────────────────────────
warmup_end   = int(TOTAL_STEPS * 0.15)    # 0  → 15%  : ramp up
aggr_end     = int(TOTAL_STEPS * 0.75)    # 15 → 75%  : peak aggressive
cooldown_end = TOTAL_STEPS                # 75 → 100% : ramp down

print(f"Generating Aggressive Rider scenario v2...")
print(f"  Total steps : {TOTAL_STEPS} ({TOTAL_STEPS * DT:.0f}s = {TOTAL_STEPS * DT / 60:.1f} min)")
print(f"  Phase 1 Warm-up   : steps 0–{warmup_end}  ({warmup_end} steps)")
print(f"  Phase 2 Aggressive: steps {warmup_end}–{aggr_end}  ({aggr_end - warmup_end} steps)")
print(f"  Phase 3 Cool-down : steps {aggr_end}–{cooldown_end}  ({cooldown_end - aggr_end} steps)")

t = np.arange(TOTAL_STEPS)

# ─────────────────────────────────────────────
#  BASE THROTTLE — three-phase envelope
# ─────────────────────────────────────────────
base_throttle = np.zeros(TOTAL_STEPS)

# Phase 1: smooth ramp 5 → 80
base_throttle[:warmup_end] = smooth_ramp(5.0, 80.0, warmup_end)

# Phase 2: hold high (90 baseline) with a gentle sine swell ±5
aggr_len = aggr_end - warmup_end
swell = 5.0 * np.sin(np.linspace(0, 2 * np.pi, aggr_len))  # ±5 slow oscillation
base_throttle[warmup_end:aggr_end] = 92.0 + swell

# Phase 3: smooth ramp 92 → 8
base_throttle[aggr_end:] = smooth_ramp(92.0, 8.0, cooldown_end - aggr_end)

base_throttle = np.clip(base_throttle, 0, 100)

# ─────────────────────────────────────────────
#  SMOOTH AR(1) NOISE  — realistic throttle variation
#  memory=0.985 → changes slowly (≈ 1–2 units/step drift)
#  amplitude=3.5 → small perturbations, max ~±15 in steady state
# ─────────────────────────────────────────────
Z_throttle     = box_muller_normal(TOTAL_STEPS, seed=SEED)
noise_throttle = ar1_walk(Z_throttle, memory=0.985, amplitude=2.0)
throttle       = np.clip(base_throttle + noise_throttle, 0, 100)

# ─────────────────────────────────────────────
#  OTHER SIGNALS  (unchanged logic from v1)
# ─────────────────────────────────────────────
Z_slope     = box_muller_normal(TOTAL_STEPS, seed=SEED + 1)
noise_slope = ar1_walk(Z_slope, memory=0.997, amplitude=0.0015)
slope       = np.clip(noise_slope, -0.10, 0.10)

regen = np.where(throttle < 10.0, 0.5, 0.0)

Z_temp       = box_muller_normal(TOTAL_STEPS, seed=SEED + 2)
noise_temp   = ar1_walk(Z_temp, memory=0.9999, amplitude=0.06)
ambient_temp = np.clip(35.0 + noise_temp, 28.0, 45.0)

trip_type = np.zeros(TOTAL_STEPS, dtype=int)

# ─────────────────────────────────────────────
#  SAVE
# ─────────────────────────────────────────────
df = pd.DataFrame({
    'step'        : t,
    'time_s'      : np.round(t * DT, 2),
    'throttle'    : np.round(throttle, 2),
    'slope'       : np.round(slope, 5),
    'regen'       : np.round(regen, 1),
    'ambient_temp': np.round(ambient_temp, 2),
    'trip_type'   : trip_type,
})

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print(f"\n  Output file : {OUTPUT_FILE}")
print(f"  Rows        : {len(df):,}")
print(f"\n  Input signal statistics:")
print(f"  {'Signal':<20} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
print(f"  {'-'*56}")
for col in ['throttle', 'slope', 'regen', 'ambient_temp']:
    print(f"  {col:<20} {df[col].min():>8.3f} {df[col].max():>8.3f} "
          f"{df[col].mean():>8.3f} {df[col].std():>8.3f}")
print(f"\n  Full throttle steps (>85%)    : "
      f"{(df['throttle'] > 85).sum():,} ({(df['throttle'] > 85).mean()*100:.1f}%)")
print(f"  Hard regen steps              : "
      f"{(df['regen'] > 0).sum():,} ({(df['regen'] > 0).mean()*100:.1f}%)")
print(f"\n  Phase-wise throttle means:")
print(f"  Warm-up   (0–{warmup_end}):   {df['throttle'][:warmup_end].mean():.1f}%")
print(f"  Aggressive({warmup_end}–{aggr_end}): {df['throttle'][warmup_end:aggr_end].mean():.1f}%")
print(f"  Cool-down ({aggr_end}–{TOTAL_STEPS}):  {df['throttle'][aggr_end:].mean():.1f}%")
print(f"\n  NOTE: Watch rotor temperature — designed to push thermal limits.")
print(f"\n  Done.")