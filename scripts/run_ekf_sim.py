"""Run 3D UAV EKF sensor fusion simulation."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_ekf import UAVStateEKF


def main() -> None:
    rng = np.random.default_rng(42)
    dt = 0.02
    t = np.arange(0.0, 15.0, dt)
    ekf = UAVStateEKF(dt=dt)

    true_pos = np.zeros((len(t), 3))
    est_pos = np.zeros((len(t), 3))

    for k, tk in enumerate(t):
        p = np.array([3.0 * np.cos(0.4 * tk), 3.0 * np.sin(0.4 * tk), 1.5 + 0.1 * tk])
        a = np.array([-0.48 * np.cos(0.4 * tk), -0.48 * np.sin(0.4 * tk), 0.0])
        true_pos[k] = p

        a_meas = a + rng.normal(0.0, 0.08, size=3)
        ekf.predict(a_meas)

        if k % 5 == 0:  # 10 Hz GPS
            ekf.update_gps(p + rng.normal(0.0, [0.6, 0.6, 1.0]))
        if k % 2 == 0:  # 25 Hz Barometer
            ekf.update_baro(float(p[2] + rng.normal(0.0, 0.25)))

        est_pos[k] = ekf.x[0:3]

    rmse = float(np.sqrt(np.mean(np.sum((true_pos - est_pos) ** 2, axis=1))))
    print(f"3D EKF Position RMSE: {rmse:.3f} m")

    plt.figure(figsize=(7, 5))
    ax = plt.axes(projection="3d")
    ax.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], "k--", label="True")
    ax.plot(est_pos[:, 0], est_pos[:, 1], est_pos[:, 2], "b-", label="EKF Estimate")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"3D UAV EKF Sensor Fusion (RMSE = {rmse:.3f} m)")
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
