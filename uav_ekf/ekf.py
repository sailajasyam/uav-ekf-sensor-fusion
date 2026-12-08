"""Extended Kalman Filter for 3D UAV position and velocity estimation."""

import numpy as np


class UAVStateEKF:
    """6-state [px, py, pz, vx, vy, vz] EKF fusing IMU accel, GPS, and Barometer."""

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.x = np.zeros(6)
        self.P = np.eye(6) * 1.0
        self.Q = np.diag([0.002, 0.002, 0.002, 0.02, 0.02, 0.02])
        self.R_gps = np.diag([0.6**2, 0.6**2, 1.0**2])
        self.R_baro = np.array([[0.25**2]])

    def predict(self, accel_meas: np.ndarray) -> np.ndarray:
        dt = self.dt
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt

        self.x[0:3] = self.x[0:3] + self.x[3:6] * dt + 0.5 * accel_meas * (dt**2)
        self.x[3:6] = self.x[3:6] + accel_meas * dt
        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy()

    def update_gps(self, z_gps: np.ndarray) -> np.ndarray:
        H = np.zeros((3, 6))
        H[:, 0:3] = np.eye(3)
        y = z_gps - H @ self.x
        S = H @ self.P @ H.T + self.R_gps
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x.copy()

    def update_baro(self, z_baro: float) -> np.ndarray:
        H = np.zeros((1, 6))
        H[0, 2] = 1.0
        y = np.array([z_baro]) - H @ self.x
        S = H @ self.P @ H.T + self.R_baro
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y).ravel()
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x.copy()
