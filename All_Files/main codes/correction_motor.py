import joblib
import os

config = {
    'seq_len'  : 50,
    'features' : ['u_d', 'u_q', 'i_d_prev', 'i_q_prev', 'motor_speed_prev', 'omega_rad', 'pm_prev', 'stator_winding_prev', 'stator_tooth_prev', 'stator_yoke_prev', 'ambient', 't_load'],
    'targets'  : ['i_d', 'i_q', 'torque', 'motor_speed', 'pm', 'stator_winding'],
}

os.makedirs('Models', exist_ok=True)
joblib.dump(config, 'Models/motor_config.joblib')
print('motor_config.joblib saved successfully')
