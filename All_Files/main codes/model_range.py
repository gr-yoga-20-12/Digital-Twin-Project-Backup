"""
Range Management Model — XGBoost
==================================
Dataset  : BMW i3 Real Driving Cycles (processed)
           range_management_train.csv
           range_management_val.csv
           range_management_test.csv

What this model does
─────────────────────
Learns how the battery state of charge changes based on
driving behaviour, road conditions, and thermal state.
Predicts SoC at next timestep and energy consumption rate.

    Input  : Throttle [%], Velocity [km/h],
             Longitudinal Acceleration [m/s^2],
             Motor Torque [Nm], slope,
             Regenerative Braking Signal,
             Battery Temperature [°C],
             Ambient Temperature [°C],
             SoC_pct_prev, energy_norm_Whkg_prev,
             Velocity_kmh_prev, trip_type

    Output : SoC [%], delta_soc, energy_norm_Whkg

In the Digital Twin flow:
    Dynamics outputs → Range Model → SoC(t), energy consumed
                                          ↓
                              Remaining range estimate

Key design:
    energy_norm_Whkg is mass-normalised (Wh/kg).
    At inference time for the e-scooter:
        scooter_energy_Wh = energy_norm_Whkg × 90 kg
        remaining_range   = (SoC/100 × 446 Wh) / avg_energy_per_km

Architecture : XGBoost (MultiOutputRegressor)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import time
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
DATA_DIR   = "Datasets/processed"
MODEL_DIR  = "Models"
PLOTS_DIR  = "Plots"

TRAIN_FILE = os.path.join(DATA_DIR, "range_management_train.csv")
VAL_FILE   = os.path.join(DATA_DIR, "range_management_val.csv")
TEST_FILE  = os.path.join(DATA_DIR, "range_management_test.csv")

# Features and targets — must match preprocess_bmw_i3.py Step 7
FEATURES = [
    'Throttle [%]',
    'Velocity [km/h]',
    'Longitudinal Acceleration [m/s^2]',
    'Motor Torque [Nm]',
    'slope',
    'Regenerative Braking Signal',
    'Battery Temperature [°C]',
    'Ambient Temperature [°C]',
    'SoC_pct_prev',
    'energy_norm_Whkg_prev',
    'Velocity_kmh_prev',
    'trip_type',
]

TARGETS = [
    'SoC [%]',
    'delta_soc',
    'energy_norm_Whkg',
]

# XGBoost hyperparameters
XGB_PARAMS = {
    'n_estimators'     : 500,
    'max_depth'        : 6,
    'learning_rate'    : 0.05,
    'subsample'        : 0.8,
    'colsample_bytree' : 0.8,
    'reg_lambda'       : 2.0,
    'reg_alpha'        : 0.1,
    'min_child_weight' : 5,
    'random_state'     : 42,
    'n_jobs'           : -1,
    'tree_method'      : 'hist',
    'verbosity'        : 0,
}

# E-scooter conversion constants
SCOOTER_MASS        = 90.0    # kg (scooter 15kg + rider 75kg)
SCOOTER_BATTERY_WH  = 446.0   # Wh (DualEMobility spec)

# Physical tolerance thresholds
TOLERANCES = {
    'SoC [%]'          : (0.5,  1.0,  '%'),
    'delta_soc'        : (0.05, 0.1,  '%'),
    'energy_norm_Whkg' : (0.0001, 0.0003, 'Wh/kg'),
}

SEP = "=" * 60
def log(msg): print(f"  {msg}")

# ══════════════════════════════════════════════
#  STEP 1 — LOAD DATA
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 1 — Load processed data")
print(SEP)

for fpath in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
    if not os.path.exists(fpath):
        raise FileNotFoundError(
            f"Cannot find '{fpath}'.\n"
            f"Run preprocess_bmw_i3.py first."
        )

df_train = pd.read_csv(TRAIN_FILE)
df_val   = pd.read_csv(VAL_FILE)
df_test  = pd.read_csv(TEST_FILE)

log(f"Train : {len(df_train):,} rows  ({df_train['trip_id'].nunique()} trips)")
log(f"Val   : {len(df_val):,} rows  ({df_val['trip_id'].nunique()} trips)")
log(f"Test  : {len(df_test):,} rows  ({df_test['trip_id'].nunique()} trips)")

missing = [c for c in FEATURES + TARGETS if c not in df_train.columns]
if missing:
    raise ValueError(f"Missing columns in training data: {missing}")
log(f"All required columns present ✅")

# SoC range check
log(f"SoC range in train: {df_train['SoC [%]'].min():.1f}% to {df_train['SoC [%]'].max():.1f}%")
log(f"SoC range in test : {df_test['SoC [%]'].min():.1f}% to {df_test['SoC [%]'].max():.1f}%")

# ══════════════════════════════════════════════
#  STEP 2 — PREPARE FEATURES AND TARGETS
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 2 — Prepare features and targets")
print(SEP)

X_train = df_train[FEATURES].values
y_train = df_train[TARGETS].values

X_val   = df_val[FEATURES].values
y_val   = df_val[TARGETS].values

X_test  = df_test[FEATURES].values
y_test  = df_test[TARGETS].values

log(f"X_train shape : {X_train.shape}")
log(f"y_train shape : {y_train.shape}")
log(f"Features      : {FEATURES}")
log(f"Targets       : {TARGETS}")

# Scale features
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)
log(f"Features scaled (StandardScaler fitted on train only)")

# ══════════════════════════════════════════════
#  STEP 3 — TRAIN MODEL
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 3 — Train XGBoost Range Management Model")
print(SEP)

log(f"XGBoost parameters:")
for k, v in XGB_PARAMS.items():
    log(f"  {k:20s} = {v}")

base_model = XGBRegressor(**XGB_PARAMS)
model      = MultiOutputRegressor(base_model, n_jobs=1)

log(f"\nTraining started...")
t_start   = time.time()
model.fit(X_train_sc, y_train)
t_elapsed = time.time() - t_start

log(f"Training complete in {t_elapsed:.1f} seconds")

# ══════════════════════════════════════════════
#  STEP 4 — EVALUATE ON VALIDATION SET
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 4 — Evaluate on validation set")
print(SEP)

y_val_pred = model.predict(X_val_sc)

log(f"{'Target':<25} {'RMSE':>10} {'MAE':>10} {'R2':>10}")
log(f"{'-'*58}")

val_metrics = {}
for i, target in enumerate(TARGETS):
    rmse = np.sqrt(mean_squared_error(y_val[:, i], y_val_pred[:, i]))
    mae  = mean_absolute_error(y_val[:, i], y_val_pred[:, i])
    r2   = r2_score(y_val[:, i], y_val_pred[:, i])
    val_metrics[target] = {'rmse': rmse, 'mae': mae, 'r2': r2}
    log(f"  {target:<23} {rmse:>10.6f} {mae:>10.6f} {r2:>10.4f}")

# ══════════════════════════════════════════════
#  STEP 5 — EVALUATE ON TEST SET
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 5 — Evaluate on test set (final)")
print(SEP)

y_test_pred = model.predict(X_test_sc)

log(f"{'Target':<25} {'RMSE':>10} {'MAE':>10} {'R2':>10}")
log(f"{'-'*58}")

test_metrics = {}
for i, target in enumerate(TARGETS):
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_test_pred[:, i]))
    mae  = mean_absolute_error(y_test[:, i], y_test_pred[:, i])
    r2   = r2_score(y_test[:, i], y_test_pred[:, i])
    test_metrics[target] = {'rmse': rmse, 'mae': mae, 'r2': r2}
    log(f"  {target:<23} {rmse:>10.6f} {mae:>10.6f} {r2:>10.4f}")

print()
log("R2 Score Guide:")
log("  R2 > 0.95 -> Excellent  [PASS]")
log("  R2 > 0.90 -> Good       [PASS]")
log("  R2 > 0.80 -> Acceptable [WARN]")
log("  R2 < 0.80 -> Needs work [FAIL]")

# ══════════════════════════════════════════════
#  STEP 6 — TOLERANCE VALIDATION
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 6 — Tolerance validation")
print(SEP)

log(f"{'Target':<25} {'Tight':>10} {'Wide':>10}  Thresholds")
log(f"{'-'*65}")

for i, target in enumerate(TARGETS):
    tight, wide, unit = TOLERANCES[target]
    pct_tight = np.mean(np.abs(y_test[:, i] - y_test_pred[:, i]) < tight) * 100
    pct_wide  = np.mean(np.abs(y_test[:, i] - y_test_pred[:, i]) < wide)  * 100
    log(f"  {target:<23} {pct_tight:>9.1f}% {pct_wide:>9.1f}%"
        f"  (+-{tight}{unit} / +-{wide}{unit})")

# ══════════════════════════════════════════════
#  STEP 7 — SCOOTER RANGE ESTIMATION DEMO
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 7 — E-Scooter range estimation demo")
print(SEP)

# Convert mass-normalised energy back to scooter energy
energy_norm_pred   = y_test_pred[:, 2]          # Wh/kg per step
scooter_energy_wh  = energy_norm_pred * SCOOTER_MASS   # Wh per step (at 0.1s)

# Energy per km — steps per km at average speed
avg_speed_ms       = df_test['Velocity [km/h]'].mean() / 3.6
steps_per_km       = 1000 / (avg_speed_ms * 0.1) if avg_speed_ms > 0 else 10000
scooter_wh_per_km  = np.mean(np.abs(scooter_energy_wh)) * steps_per_km

# Remaining range at different SoC levels
log(f"Mass-normalised energy -> scooter conversion:")
log(f"  Scooter mass          : {SCOOTER_MASS} kg")
log(f"  Scooter battery       : {SCOOTER_BATTERY_WH} Wh")
log(f"  Avg speed (test set)  : {avg_speed_ms*3.6:.1f} km/h")
log(f"  Est. energy per km    : {scooter_wh_per_km:.2f} Wh/km")
log("")
log(f"  Predicted remaining range at various SoC levels:")
log(f"  {'SoC':>8}  {'Remaining Range':>18}")
log(f"  {'-'*30}")
for soc in [100, 80, 60, 40, 20, 10]:
    available_wh   = (soc / 100) * SCOOTER_BATTERY_WH
    remaining_km   = available_wh / scooter_wh_per_km if scooter_wh_per_km > 0 else 0
    log(f"  {soc:>7}%  {remaining_km:>15.1f} km")

# ══════════════════════════════════════════════
#  STEP 8 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 8 — Feature importance")
print(SEP)

for i, target in enumerate(TARGETS):
    importance = model.estimators_[i].feature_importances_
    fi_df = pd.DataFrame({
        'feature'   : FEATURES,
        'importance': importance
    }).sort_values('importance', ascending=False)
    log(f"\nTop features for predicting {target}:")
    for _, row in fi_df.head(6).iterrows():
        bar = '|' * int(row['importance'] * 40)
        log(f"  {row['feature']:<35} {row['importance']:.4f}  {bar}")

# ══════════════════════════════════════════════
#  STEP 9 — SAVE DIAGNOSTIC PLOTS
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 9 — Save diagnostic plots")
print(SEP)

os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Plot 1: Predicted vs Actual ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Range Management Model — Predictions vs Actual (Test Set)',
             fontsize=13)

n_plot = min(5000, len(y_test))
idx    = np.random.choice(len(y_test), n_plot, replace=False)

plot_labels = ['SoC [%]', 'Delta SoC [%]', 'Energy norm [Wh/kg]']
for i, (target, label) in enumerate(zip(TARGETS, plot_labels)):
    ax = axes[i]
    ax.scatter(y_test[idx, i], y_test_pred[idx, i],
               alpha=0.3, s=5, color='steelblue')
    mn = min(y_test[:, i].min(), y_test_pred[:, i].min())
    mx = max(y_test[:, i].max(), y_test_pred[:, i].max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
    r2   = test_metrics[target]['r2']
    rmse = test_metrics[target]['rmse']
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.set_title(f'{label}\nR2={r2:.4f}  RMSE={rmse:.6f}')
    ax.legend(fontsize=8)

plt.tight_layout()
pred_path = os.path.join(PLOTS_DIR, 'range_predictions_vs_actual.png')
plt.savefig(pred_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {pred_path}")

# ── Plot 2: SoC time series over a test trip ──
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Range Management — Time-Series Prediction (Test Trip Segment)',
             fontsize=13)

n_ts = min(1000, len(y_test))
ts_labels = ['SoC [%]', 'Delta SoC [%/step]', 'Energy norm [Wh/kg]']
colors     = ['steelblue', 'darkorange', 'green']

for i, (target, label, color) in enumerate(zip(TARGETS, ts_labels, colors)):
    axes[i].plot(y_test[:n_ts, i],      label='Actual',
                 color=color, linewidth=1.2)
    axes[i].plot(y_test_pred[:n_ts, i], label='Predicted',
                 color='red', linewidth=1.0, linestyle='--', alpha=0.8)
    r2 = test_metrics[target]['r2']
    axes[i].set_ylabel(label)
    axes[i].set_title(f'{label}  R2={r2:.4f}')
    axes[i].legend(fontsize=9)
    axes[i].set_xlabel('Timestep (0.1s intervals)')

plt.tight_layout()
ts_path = os.path.join(PLOTS_DIR, 'range_timeseries.png')
plt.savefig(ts_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {ts_path}")

# ── Plot 3: Feature importance ──
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Range Management — Feature Importance per Target', fontsize=13)

for i, target in enumerate(TARGETS):
    importance = model.estimators_[i].feature_importances_
    fi_df = pd.DataFrame({'feature': FEATURES, 'importance': importance})
    fi_df = fi_df.sort_values('importance', ascending=True)
    axes[i].barh(fi_df['feature'], fi_df['importance'], color='steelblue')
    axes[i].set_title(target)
    axes[i].set_xlabel('Importance Score')

plt.tight_layout()
fi_path = os.path.join(PLOTS_DIR, 'range_feature_importance.png')
plt.savefig(fi_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {fi_path}")

# ── Plot 4: SoC prediction over full test set ──
# Show actual vs predicted SoC curve across all test trips
fig, ax = plt.subplots(figsize=(16, 5))
fig.suptitle('Range Management — SoC Prediction vs Actual (Full Test Set)',
             fontsize=13)

n_show = min(5000, len(y_test))
ax.plot(y_test[:n_show, 0],      label='Actual SoC',
        color='steelblue', linewidth=1.0)
ax.plot(y_test_pred[:n_show, 0], label='Predicted SoC',
        color='darkorange', linewidth=1.0, linestyle='--', alpha=0.8)
ax.set_xlabel('Timestep')
ax.set_ylabel('SoC [%]')
r2   = test_metrics['SoC [%]']['r2']
rmse = test_metrics['SoC [%]']['rmse']
ax.set_title(f'SoC Tracking  R2={r2:.4f}  RMSE={rmse:.4f}%')
ax.legend()

plt.tight_layout()
soc_path = os.path.join(PLOTS_DIR, 'range_soc_tracking.png')
plt.savefig(soc_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {soc_path}")

# ── Plot 5: Residuals distribution ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Range Management — Residuals Distribution', fontsize=13)

for i, (target, label) in enumerate(zip(TARGETS, plot_labels)):
    residuals = y_test[:, i] - y_test_pred[:, i]
    axes[i].hist(residuals, bins=80, color='steelblue',
                 alpha=0.7, edgecolor='white')
    axes[i].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[i].axvline(residuals.mean(), color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'Mean={residuals.mean():.5f}')
    axes[i].set_xlabel('Residual')
    axes[i].set_ylabel('Count')
    axes[i].set_title(label)
    axes[i].legend(fontsize=8)

plt.tight_layout()
res_path = os.path.join(PLOTS_DIR, 'range_residuals.png')
plt.savefig(res_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {res_path}")

# ══════════════════════════════════════════════
#  STEP 10 — SAVE MODEL AND SCALER
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 10 — Save model and scaler")
print(SEP)

os.makedirs(MODEL_DIR, exist_ok=True)

model_path  = os.path.join(MODEL_DIR, "range_model.joblib")
scaler_path = os.path.join(MODEL_DIR, "range_scaler.joblib")

joblib.dump(model,  model_path)
joblib.dump(scaler, scaler_path)

log(f"Saved model  : {model_path}")
log(f"Saved scaler : {scaler_path}")

# Save scooter conversion config
config_path = os.path.join(MODEL_DIR, "range_config.joblib")
config = {
    'scooter_mass_kg'      : SCOOTER_MASS,
    'scooter_battery_wh'   : SCOOTER_BATTERY_WH,
    'features'             : FEATURES,
    'targets'              : TARGETS,
    'energy_norm_target_idx': 2,
    'soc_target_idx'       : 0,
    'delta_soc_target_idx' : 1,
}
joblib.dump(config, config_path)
log(f"Saved config : {config_path}")

# Save metrics
metrics_path = os.path.join(MODEL_DIR, "range_metrics.txt")
with open(metrics_path, 'w', encoding='utf-8') as f:
    f.write("Range Management Model - Evaluation Metrics\n")
    f.write("=" * 50 + "\n\n")
    f.write("VALIDATION SET\n")
    for target, m in val_metrics.items():
        f.write(f"  {target}: RMSE={m['rmse']:.6f}, "
                f"MAE={m['mae']:.6f}, R2={m['r2']:.4f}\n")
    f.write("\nTEST SET\n")
    for target, m in test_metrics.items():
        f.write(f"  {target}: RMSE={m['rmse']:.6f}, "
                f"MAE={m['mae']:.6f}, R2={m['r2']:.4f}\n")
    f.write(f"\nTraining time : {t_elapsed:.1f} seconds\n")
    f.write(f"Training rows : {len(df_train):,}\n")
    f.write(f"Training trips: {df_train['trip_id'].nunique()}\n")
    f.write(f"\nScooter conversion:\n")
    f.write(f"  Scooter mass    : {SCOOTER_MASS} kg\n")
    f.write(f"  Battery capacity: {SCOOTER_BATTERY_WH} Wh\n")
    f.write(f"  energy_norm x {SCOOTER_MASS} = scooter Wh per step\n")

log(f"Saved metrics: {metrics_path}")

# ══════════════════════════════════════════════
#  FINAL SUMMARY
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  RANGE MANAGEMENT MODEL COMPLETE")
print(SEP)
print(f"""
  Model      : XGBoost MultiOutputRegressor
  Features   : {len(FEATURES)}
  Targets    : {len(TARGETS)}  ->  {TARGETS}
  Train rows : {len(df_train):,}
  Train time : {t_elapsed:.1f} seconds

  TEST RESULTS:
""")
for target, m in test_metrics.items():
    tight, wide, unit = TOLERANCES[target]
    pct = np.mean(np.abs(
        y_test[:, TARGETS.index(target)] -
        y_test_pred[:, TARGETS.index(target)]) < tight) * 100
    status = "[PASS]" if m['r2'] > 0.95 else ("[PASS]" if m['r2'] > 0.90
             else ("[WARN]" if m['r2'] > 0.80 else "[FAIL]"))
    print(f"    {target:<25} R2={m['r2']:.4f}  "
          f"RMSE={m['rmse']:.6f}  {pct:.1f}% within +-{tight}{unit}  {status}")

print(f"""
  Scooter range estimation:
    energy_norm_Whkg x {SCOOTER_MASS} kg = scooter Wh per step
    remaining_range = (SoC/100 x {SCOOTER_BATTERY_WH} Wh) / avg_Wh_per_km

  Saved to {MODEL_DIR}/
    range_model.joblib     <- load this for Digital Twin
    range_scaler.joblib    <- apply before prediction
    range_config.joblib    <- scooter conversion constants
    range_metrics.txt      <- full metrics report

  Plots saved to {PLOTS_DIR}/
    range_predictions_vs_actual.png
    range_timeseries.png
    range_feature_importance.png
    range_soc_tracking.png
    range_residuals.png

  ============================================================
  ALL 4 MODELS COMPLETE - READY FOR DIGITAL TWIN DASHBOARD
  ============================================================

  Models/
    controller_model.joblib      Motor Controller  (XGBoost)
    motor_model.keras            Motor Performance (LSTM)
    dynamics_model.joblib        Vehicle Dynamics  (XGBoost)
    range_model.joblib           Range Management  (XGBoost)

  Next step:
    Build the Digital Twin dashboard
    (Streamlit or Plotly Dash — connects all 4 models)
""")
