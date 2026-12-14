# PumpPulse — Edge Acoustic Anomaly Detection

Unsupervised acoustic anomaly detection for industrial water pumps and fans using a lightweight **2D Convolutional Autoencoder** (`4,809` parameters), quantized to **Full-INT8 TFLite** (`10.62 KB`) and deployed on a simulated **ESP32-WROOM-32 (Wokwi + TFLite Micro)** alongside a live-microphone **Streamlit** dashboard.

## What Was Built
- **Leak-Free Data Pipeline (`pumppulse/src/preprocess.py`)**: Clip-level train/val/test split of MIMII `6_dB_pump` and `6_dB_fan` into `(64, 32, 1)` Log-Mel patches + a `fan_phone_sim` split (300–3400 Hz bandpass + room noise).
- **Tiny Autoencoder (`pumppulse/src/model.py`, `train.py`)**: Trained exclusively on normal pump frames using TFLite-Micro-safe ops (`Conv2D`, `MaxPooling2D`, static `Resizing`).
- **Evaluation & Cross-Machine Adaptation (`pumppulse/src/evaluate.py`)**:
  - Pump Test: `ROC-AUC = 0.6032`, `F1 = 0.6393`, `Abnormal Recall = 97.37%`
  - Fan Phone-Sim (2-epoch adapt): `ROC-AUC = 0.7111`, `F1 = 0.5798`, `Abnormal Recall = 84.14%`
- **TFLite Quantization (`pumppulse/src/export_edge.py`)**:
  - `pumppulse_fp32.tflite`: `19.36 KB` (`ROC-AUC = 0.6032`)
  - `pumppulse_int8.tflite`: `10.62 KB` (`ROC-AUC = 0.6067`, 45% smaller)
- **ESP32 TFLite Micro (`pumppulse/esp32_wokwi/`)**: Compiled with `Chirale_TensorFlowLite` (`Arena Used = 22,948 B`, `Model Flash = 10,880 B`, `2388.06 ms/frame`), toggling Green LED (`NORMAL`) vs Red LED + Buzzer (`ANOMALY DETECTED`).
- **Live Demo (`pumppulse/app/streamlit_app.py`)**: Real-time microphone / `.wav` inference with RMS silence gating and residual error heatmaps.

## Dataset Attribution
- **MIMII Dataset** (*Malfunctioning Industrial Machine Investigation and Inspection*): `6_dB_pump.zip` and `6_dB_fan.zip` from [Zenodo Record 3384388](https://zenodo.org/records/3384388) (Hitachi, Ltd.).

## Quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r pumppulse\requirements.txt

python pumppulse\src\download_data.py --cleanup
python pumppulse\src\preprocess.py
python pumppulse\src\train.py
python pumppulse\src\evaluate.py
python pumppulse\src\export_edge.py
streamlit run pumppulse\app\streamlit_app.py
```
