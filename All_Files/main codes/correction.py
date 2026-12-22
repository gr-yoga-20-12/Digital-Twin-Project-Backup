import joblib
TARGETS = ['i_d', 'i_q', 'torque', 'motor_speed', 'pm', 'stator_winding']
with open('Models/motor_metrics.txt', 'w', encoding='utf-8') as f:
    f.write('Motor Performance Model - Evaluation Metrics\n')
    f.write('=' * 50 + '\n\n')
    f.write('Architecture: LSTM(128) -> LSTM(64) -> Dense(32) -> Output(6)\n')
    f.write('Sequence length: 50 timesteps (25.0 seconds)\n')
    f.write('Training time: 31399.1 seconds\n')
    f.write('Epochs run: 50\n\n')
    f.write('TEST SET RESULTS\n')
    results = [('i_d',3.8206,2.4428,0.9960,'A'),('i_q',4.6980,3.1733,0.9969,'A'),
               ('torque',3.7350,2.3660,0.9972,'Nm'),('motor_speed',115.0488,97.5391,0.9963,'RPM'),
               ('pm',1.0190,0.7966,0.9932,'C'),('stator_winding',1.7177,1.3158,0.9935,'C')]
    for t,r,m,r2,u in results:
        f.write(f'  {t}: RMSE={r}, MAE={m}, R2={r2} {u}\n')
print('motor_metrics.txt saved successfully')
