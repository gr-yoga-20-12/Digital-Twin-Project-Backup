"""
Vehicle Dynamics Model — XGBoost
==================================
Dataset  : BMW i3 Real Driving Cycles (processed)
           vehicle_dynamics_train.csv
           vehicle_dynamics_val.csv
           vehicle_dynamics_test.csv

What this model does
─────────────────────
Learns how the vehicle responds to throttle input and road
conditions — predicting speed, acceleration, and motor torque
at the next timestep.

    Input  : Throttle [%], Velocity_kmh_prev, velocity_ms_prev,
             Longitudinal_Acceleration_ms2_prev, Motor_Torque_Nm_prev,
             slope, Regenerative Braking Signal,
             Ambient Temperature [°C], trip_type
    Output : Velocity [km/h], Longitudinal Acceleration [m/s^2],
             Motor Torque [Nm]

In the Digital Twin flow:
    Throttle + Road conditions → Dynamics Model → Speed, Accel, Torque
                                                        ↓
                                               Range Model input

Architecture : XGBoost (MultiOutputRegressor)
Reason       : Vehicle dynamics is a mapping from inputs to outputs
               at each timestep. With 890k rows and clean features,
               XGBoost gives high accuracy with fast training.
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

TRAIN_FILE = os.path.join(DATA_DIR, "vehicle_dynamics_train.csv")
VAL_FILE   = os.path.join(DATA_DIR, "vehicle_dynamics_val.csv")
TEST_FILE  = os.path.join(DATA_DIR, "vehicle_dynamics_test.csv")

# Features and targets — must match preprocess_bmw_i3.py Step 7
FEATURES = [
    'Throttle [%]',
    'Velocity_kmh_prev',
    'velocity_ms_prev',
    'Longitudinal_Acceleration_ms2_prev',
    'Motor_Torque_Nm_prev',
    'slope',
    'Regenerative Braking Signal',
    'Ambient Temperature [°C]',
    'trip_type',
]

TARGETS = [
    'Velocity [km/h]',
    'Longitudinal Acceleration [m/s^2]',
    'Motor Torque [Nm]',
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

# Physical tolerance thresholds for validation
TOLERANCES = {
    'Velocity [km/h]'                    : (2.0,  5.0,  'km/h'),
    'Longitudinal Acceleration [m/s^2]'  : (0.3,  0.5,  'm/s²'),
    'Motor Torque [Nm]'                  : (10.0, 20.0, 'Nm'),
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

# Verify columns
missing = [c for c in FEATURES + TARGETS if c not in df_train.columns]
if missing:
    raise ValueError(f"Missing columns in training data: {missing}")
log(f"All required columns present ✅")

# Trip type distribution
for split_name, split_df in [('Train', df_train), ('Val', df_val), ('Test', df_test)]:
    n_a = (split_df['trip_type'] == 0).sum()
    n_b = (split_df['trip_type'] == 1).sum()
    log(f"{split_name} trip_type: TripA(summer)={n_a:,}  TripB(winter)={n_b:,}")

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
print("  STEP 3 — Train XGBoost Vehicle Dynamics Model")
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

log(f"{'Target':<40} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
log(f"{'-'*68}")

val_metrics = {}
for i, target in enumerate(TARGETS):
    rmse = np.sqrt(mean_squared_error(y_val[:, i], y_val_pred[:, i]))
    mae  = mean_absolute_error(y_val[:, i], y_val_pred[:, i])
    r2   = r2_score(y_val[:, i], y_val_pred[:, i])
    val_metrics[target] = {'rmse': rmse, 'mae': mae, 'r2': r2}
    log(f"  {target:<38} {rmse:>8.4f} {mae:>8.4f} {r2:>8.4f}")

# ══════════════════════════════════════════════
#  STEP 5 — EVALUATE ON TEST SET
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 5 — Evaluate on test set (final)")
print(SEP)

y_test_pred = model.predict(X_test_sc)

log(f"{'Target':<40} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
log(f"{'-'*68}")

test_metrics = {}
for i, target in enumerate(TARGETS):
    rmse = np.sqrt(mean_squared_error(y_test[:, i], y_test_pred[:, i]))
    mae  = mean_absolute_error(y_test[:, i], y_test_pred[:, i])
    r2   = r2_score(y_test[:, i], y_test_pred[:, i])
    test_metrics[target] = {'rmse': rmse, 'mae': mae, 'r2': r2}
    log(f"  {target:<38} {rmse:>8.4f} {mae:>8.4f} {r2:>8.4f}")

print()
log("R² Score Guide:")
log("  R² > 0.95 → Excellent  ✅")
log("  R² > 0.90 → Good       ✅")
log("  R² > 0.80 → Acceptable ⚠️")
log("  R² < 0.80 → Needs work ❌")

# ══════════════════════════════════════════════
#  STEP 6 — TOLERANCE VALIDATION
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 6 — Tolerance validation")
print(SEP)

log(f"{'Target':<40} {'Tight':>10} {'Wide':>10}  Thresholds")
log(f"{'-'*75}")

for i, target in enumerate(TARGETS):
    tight, wide, unit = TOLERANCES[target]
    pct_tight = np.mean(np.abs(y_test[:, i] - y_test_pred[:, i]) < tight) * 100
    pct_wide  = np.mean(np.abs(y_test[:, i] - y_test_pred[:, i]) < wide)  * 100
    log(f"  {target:<38} {pct_tight:>9.1f}% {pct_wide:>9.1f}%  "
        f"(±{tight}{unit} / ±{wide}{unit})")

# ══════════════════════════════════════════════
#  STEP 7 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 7 — Feature importance")
print(SEP)

for i, target in enumerate(TARGETS):
    importance = model.estimators_[i].feature_importances_
    fi_df = pd.DataFrame({
        'feature'   : FEATURES,
        'importance': importance
    }).sort_values('importance', ascending=False)
    log(f"\nTop features for predicting {target}:")
    for _, row in fi_df.iterrows():
        bar = '█' * int(row['importance'] * 40)
        log(f"  {row['feature']:<40} {row['importance']:.4f}  {bar}")

# ══════════════════════════════════════════════
#  STEP 8 — SAVE DIAGNOSTIC PLOTS
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 8 — Save diagnostic plots")
print(SEP)

os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Plot 1: Predicted vs Actual ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Vehicle Dynamics Model — Predictions vs Actual (Test Set)', fontsize=13)

n_plot = min(5000, len(y_test))
idx    = np.random.choice(len(y_test), n_plot, replace=False)

for i, target in enumerate(TARGETS):
    ax = axes[i]
    ax.scatter(y_test[idx, i], y_test_pred[idx, i],
               alpha=0.3, s=5, color='steelblue')
    mn = min(y_test[:, i].min(), y_test_pred[:, i].min())
    mx = max(y_test[:, i].max(), y_test_pred[:, i].max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
    r2   = test_metrics[target]['r2']
    rmse = test_metrics[target]['rmse']
    ax.set_xlabel(f'Actual')
    ax.set_ylabel(f'Predicted')
    ax.set_title(f'{target}\nR²={r2:.4f}  RMSE={rmse:.3f}')
    ax.legend(fontsize=8)

plt.tight_layout()
pred_path = os.path.join(PLOTS_DIR, 'dynamics_predictions_vs_actual.png')
plt.savefig(pred_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {pred_path}")

# ── Plot 2: Time-series for one test trip ──
# Take first 1000 rows of test set (one trip segment)
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
fig.suptitle('Vehicle Dynamics — Time-Series Prediction (Test Trip Segment)', fontsize=13)

n_ts = min(1000, len(y_test))
labels = ['Velocity [km/h]', 'Acceleration [m/s²]', 'Motor Torque [Nm]']
colors = ['steelblue', 'darkorange', 'green']

for i, (target, label, color) in enumerate(zip(TARGETS, labels, colors)):
    axes[i].plot(y_test[:n_ts, i],      label='Actual',
                 color=color,      linewidth=1.2)
    axes[i].plot(y_test_pred[:n_ts, i], label='Predicted',
                 color='red',      linewidth=1.0, linestyle='--', alpha=0.8)
    r2 = test_metrics[target]['r2']
    axes[i].set_ylabel(label)
    axes[i].set_title(f'{label}  —  R²={r2:.4f}')
    axes[i].legend(fontsize=9)
    axes[i].set_xlabel('Timestep (0.1s intervals)')

plt.tight_layout()
ts_path = os.path.join(PLOTS_DIR, 'dynamics_timeseries.png')
plt.savefig(ts_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {ts_path}")

# ── Plot 3: Feature importance ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Vehicle Dynamics — Feature Importance per Target', fontsize=13)

for i, target in enumerate(TARGETS):
    importance = model.estimators_[i].feature_importances_
    fi_df = pd.DataFrame({'feature': FEATURES, 'importance': importance})
    fi_df = fi_df.sort_values('importance', ascending=True)
    axes[i].barh(fi_df['feature'], fi_df['importance'], color='steelblue')
    axes[i].set_title(target)
    axes[i].set_xlabel('Importance Score')

plt.tight_layout()
fi_path = os.path.join(PLOTS_DIR, 'dynamics_feature_importance.png')
plt.savefig(fi_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {fi_path}")

# ── Plot 4: Residuals distribution ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Vehicle Dynamics — Residuals Distribution (Test Set)', fontsize=13)

for i, target in enumerate(TARGETS):
    residuals = y_test[:, i] - y_test_pred[:, i]
    axes[i].hist(residuals, bins=80, color='steelblue', alpha=0.7, edgecolor='white')
    axes[i].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[i].axvline(residuals.mean(), color='orange',
                    linestyle='--', linewidth=1.5,
                    label=f'Mean={residuals.mean():.3f}')
    axes[i].set_xlabel('Residual')
    axes[i].set_ylabel('Count')
    rmse = test_metrics[target]['rmse']
    axes[i].set_title(f'{target}\nRMSE={rmse:.4f}')
    axes[i].legend(fontsize=8)

plt.tight_layout()
res_path = os.path.join(PLOTS_DIR, 'dynamics_residuals.png')
plt.savefig(res_path, dpi=150, bbox_inches='tight')
plt.close()
log(f"Saved: {res_path}")

# ══════════════════════════════════════════════
#  STEP 9 — SAVE MODEL AND SCALER
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  STEP 9 — Save model and scaler")
print(SEP)

os.makedirs(MODEL_DIR, exist_ok=True)

model_path  = os.path.join(MODEL_DIR, "dynamics_model.joblib")
scaler_path = os.path.join(MODEL_DIR, "dynamics_scaler.joblib")

joblib.dump(model,  model_path)
joblib.dump(scaler, scaler_path)

log(f"Saved model  : {model_path}")
log(f"Saved scaler : {scaler_path}")

# Save metrics
metrics_path = os.path.join(MODEL_DIR, "dynamics_metrics.txt")
with open(metrics_path, 'w') as f:
    f.write("Vehicle Dynamics Model — Evaluation Metrics\n")
    f.write("=" * 50 + "\n\n")
    f.write("VALIDATION SET\n")
    for target, m in val_metrics.items():
        f.write(f"  {target}: RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R²={m['r2']:.4f}\n")
    f.write("\nTEST SET\n")
    for target, m in test_metrics.items():
        f.write(f"  {target}: RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R²={m['r2']:.4f}\n")
    f.write(f"\nTraining time : {t_elapsed:.1f} seconds\n")
    f.write(f"Training rows : {len(df_train):,}\n")
    f.write(f"Training trips: {df_train['trip_id'].nunique()}\n")
    f.write(f"Features used : {FEATURES}\n")
    f.write(f"Targets       : {TARGETS}\n")

log(f"Saved metrics: {metrics_path}")

# ══════════════════════════════════════════════
#  FINAL SUMMARY
# ══════════════════════════════════════════════
print(f"\n{SEP}")
print("  VEHICLE DYNAMICS MODEL COMPLETE")
print(SEP)
print(f"""
  Model      : XGBoost MultiOutputRegressor
  Features   : {len(FEATURES)}
  Targets    : {len(TARGETS)}  →  {TARGETS}
  Train rows : {len(df_train):,}
  Train time : {t_elapsed:.1f} seconds

  TEST RESULTS:
""")
for target, m in test_metrics.items():
    tight, wide, unit = TOLERANCES[target]
    pct = np.mean(np.abs(
        y_test[:, TARGETS.index(target)] -
        y_test_pred[:, TARGETS.index(target)]) < tight) * 100
    status = "✅" if m['r2'] > 0.95 else ("✅" if m['r2'] > 0.90 else
             ("⚠️" if m['r2'] > 0.80 else "❌"))
    print(f"    {target:<40} R²={m['r2']:.4f}  "
          f"RMSE={m['rmse']:.4f}  {pct:.1f}% within ±{tight}{unit}  {status}")

print(f"""
  Saved to {MODEL_DIR}/
    dynamics_model.joblib    ← load this for Digital Twin
    dynamics_scaler.joblib   ← apply before prediction
    dynamics_metrics.txt     ← full metrics report

  Plots saved to {PLOTS_DIR}/
    dynamics_predictions_vs_actual.png
    dynamics_timeseries.png
    dynamics_feature_importance.png
    dynamics_residuals.png

  Next step:
    Run model_range_management.py  (XGBoost on BMW i3)
""")
