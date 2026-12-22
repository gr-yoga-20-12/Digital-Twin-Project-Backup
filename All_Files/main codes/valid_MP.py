import pandas as pd
import numpy as np
import joblib

model  = joblib.load('Models/controller_model.joblib')
scaler = joblib.load('Models/controller_scaler.joblib')

df = pd.read_csv('Datasets/processed/motor_test.csv')

FEATURES = ['throttle_proxy','i_d_prev','i_q_prev',
            'motor_speed_prev','pm_prev','stator_winding_prev',
            'ambient','duty_cycle_prev']
TARGETS  = ['u_d','u_q']

X = scaler.transform(df[FEATURES].values)
y_pred = model.predict(X)
y_true = df[TARGETS].values

# Check: what % of predictions are within 5V of actual?
for i, t in enumerate(TARGETS):
    within_5v = np.mean(np.abs(y_true[:,i] - y_pred[:,i]) < 5.0) * 100
    within_10v = np.mean(np.abs(y_true[:,i] - y_pred[:,i]) < 10.0) * 100
    print(f'{t}: {within_5v:.1f}% within 5V,  {within_10v:.1f}% within 10V')