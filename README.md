# UAV EKF Sensor Fusion (IMU + GPS + Barometer)

A pure-Python (**NumPy + Matplotlib**) **Extended Kalman Filter (EKF)** fusing high-rate IMU acceleration with noisy GPS position and barometer altitude for 3D UAV state estimation.

---

## 1. Module & I/O Specification

| Module | File | Method / Formulation | Inputs (`in`) | Outputs (`out`) |
| :--- | :--- | :--- | :--- | :--- |
| **EKF Estimator** | `uav_ekf/ekf.py` | Predict (IMU) + Update (GPS / Baro) | `accel`, `gps_pos`, `baro_z`, $\Delta t$ | State $\hat{x} \in \mathbb{R}^6$, cov $P$ |
| **Sensor Models** | `uav_ekf/sensors.py` | Biased IMU + Gaussian GPS & Baro | True $(p, v, a)$, noise std | Noisy measurements |
| **Demo Script** | `scripts/run_ekf_sim.py` | 3D helical flight with sensor fusion | — | True vs EKF RMSE plots |
| **Unit Tests** | `tests/test_ekf.py` | Estimation RMSE < raw GPS noise | — | `unittest` pass/fail |

---

## 2. Run & Test Commands

```bash
pip install -r requirements.txt
python scripts/run_ekf_sim.py
python -m unittest discover -s tests -v
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
