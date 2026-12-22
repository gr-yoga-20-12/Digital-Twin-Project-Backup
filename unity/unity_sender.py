import socket
import json
import time
import math

def send_to_unity(data: dict, host='127.0.0.1', port=5005):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect((host, port))
            payload = json.dumps(data).encode('utf-8')
            s.sendall(payload)
    except (ConnectionRefusedError, TimeoutError):
        pass  # Unity not running, skip silently

if __name__ == "__main__":
    print("Sending test data to Unity... Press Ctrl+C to stop.")
    t = 0
    while True:
        # Simulated sine-wave data to test all gauges
        data = {
            "speed":           round(30 + 20 * math.sin(t), 2),
            "rpm":             round(1500 + 500 * math.sin(t), 1),
            "motor_temp":      round(40 + 50 * math.sin(t * 0.3), 2),  # will cross 80 threshold
            "soc":             round(max(0, 100 - t * 2), 2),           # drains over time
            "remaining_range": round(max(0, 35 - t * 0.5), 2),
            "torque":          round(10 + 5 * math.sin(t), 2),
            "throttle":        round(0.5 + 0.4 * math.sin(t), 2)
        }
        send_to_unity(data)
        print(f"Sent: Speed={data['speed']} RPM={data['rpm']} Temp={data['motor_temp']} SoC={data['soc']}")
        t += 0.1
        time.sleep(0.1)  # 10 Hz update rate