# PumpPulse: Edge Acoustic Anomaly Detection (TinyThink Sprint)

Unsupervised acoustic anomaly detection for industrial water pumps and fans using a lightweight 2D Convolutional Autoencoder (`< 5,000` parameters), quantized to Full-INT8 TensorFlow Lite (`.tflite`) for ESP32-WROOM-32 deployment (demonstrated via Wokwi TFLite Micro simulation + live microphone Streamlit dashboard).

## Dataset & Attribution
- **MIMII Dataset** (*Malfunctioning Industrial Machine Investigation and Inspection*): `6_dB_pump.zip` and `6_dB_fan.zip` from [Zenodo Record 3384388](https://zenodo.org/records/3384388) (Hitachi, Ltd.).

## Quickstart (inside `.venv`)
```powershell
# 1. Activate virtual environment
.\.venv\Scripts\activate

# 2. Download & extract MIMII 6dB pump + fan datasets
python pumppulse\src\download_data.py --cleanup

# 3. Preprocess (leak-free clip split + Log-Mel + fan_phone_sim)
python pumppulse\src\preprocess.py

# 4. Train autoencoder on normal pump frames only
python pumppulse\src\train.py

# 5. Evaluate (ROC-AUC, F1, Confusion Matrix, 2-epoch fan_phone_sim adaptation)
python pumppulse\src\evaluate.py

# 6. Export FP32 & Full-INT8 .tflite + ESP32 C headers & benchmark
python pumppulse\src\export_edge.py

# 7. Launch live Streamlit demo
streamlit run pumppulse\app\streamlit_app.py
```
