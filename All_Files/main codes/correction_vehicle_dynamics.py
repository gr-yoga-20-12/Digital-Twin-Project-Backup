import pandas as pd
import numpy as np

df   = pd.read_csv('Datasets/processed/vehicle_dynamics_test.csv')
trip = df[df['trip_id'] == 'TripB30'].reset_index(drop=True)

print('Available columns:')
print(list(trip.columns))
print()

print('TripB30 — Steps 180 to 220 (around the drift point)')
print(trip[['Velocity [km/h]',
            'Motor Torque [Nm]',
            'Longitudinal Acceleration [m/s^2]',
            'slope',
            'Throttle [%]']].iloc[180:220].to_string())

print()
print('Speed stats by window:')
for w in range(5):
    start = w * 100
    end   = (w + 1) * 100
    chunk = trip.iloc[start:end]
    print(f'  Window {w+1} (steps {start}-{end}): '
          f'avg_speed={chunk["Velocity [km/h]"].mean():.1f} km/h  '
          f'avg_throttle={chunk["Throttle [%]"].mean():.1f}%  '
          f'avg_torque={chunk["Motor Torque [Nm]"].mean():.1f} Nm  '
          f'max_accel={chunk["Longitudinal Acceleration [m/s^2]"].abs().max():.2f} m/s2  '
          f'slope_range={chunk["slope"].min():.3f} to {chunk["slope"].max():.3f}')
