# PumpPulse — 5-Slide Presentation & 3-Minute Video Guide (CO1–CO5)

> **Upfront Simulation Disclosure (Required by Exam Brief):**  
> *"Due to hardware unavailability, ESP32-WROOM-32 deployment is demonstrated using an approved Wokwi ESP32 TFLite Micro simulation alongside live microphone inference using the quantized `.tflite` model."*

---

## Strict 5-Slide Deck Outline

### Slide 1 — Problem, SDG & Edge Justification *(CO1)*
- **Title:** *PumpPulse: Edge Acoustic Anomaly Detection for Water Pumps & Fans* *(replace with your exact allotted TinyThink Sprint title)*
- **SDG Addressed:** **SDG 6 (Clean Water & Sanitation)** & **SDG 9 (Industry, Innovation & Infrastructure)** — preventing unplanned water pump & motor failures.
- **Target User:** Rural/municipal water treatment operators & facility maintenance teams.
- **Primary Edge Constraints:**
  - **Bandwidth & Cost:** Continuous 16 kHz audio streaming (~256 kbps) is infeasible at remote pump stations.
  - **Latency & Privacy:** On-device anomaly alerting in seconds without cloud dependency.
- **Simulation Note:** State upfront that ESP32-WROOM-32 deployment is shown via Wokwi TFLite Micro simulation.

### Slide 2 — Leak-Free Workflow & Tiny Autoencoder Architecture *(CO1)*
- **End-to-End Block Diagram:** `16 kHz Audio → Log-Mel (64×32×1) → 2D Conv Autoencoder → Full-INT8 TFLite → ESP32 TFLite Micro → LED/Buzzer & Dashboard Alert`
- **Leak-Free Dataset Preparation (MIMII 6dB, Zenodo Record 3384388):**
  - Split **at the clip level first** before slicing into 1s (`64×32`) patches:
    - Pump: `2,624` train normal (`47,232` patches), `562` val normal (`10,116`), `563` test normal + `456` test abnormal (`18,342`).
    - `fan_phone_sim`: 300–3400 Hz telephony bandpass + Gaussian room noise (`21,996` adapt + `77,904` test patches).
  - Normalization (`mean = -27.3961`, `std = 11.4701`) computed **only** on `train_normal`.
- **Architecture (`4,809` params, 128-dim bottleneck):**
  - Encoder: `Conv2D(8) → MaxPool → Conv2D(16) → MaxPool → Conv2D(4) → MaxPool`
  - Decoder: `Resizing(nearest) → Conv2D(16) → Resizing(nearest) → Conv2D(8) → Resizing(nearest) → Conv2D(1)`
  - *Design Reason:* `Resizing(nearest)` avoids `Conv2DTranspose` (often unsupported in TFLite Micro) and keeps peak SRAM under 25 KB.

### Slide 3 — TFLite Optimization & Benchmarking *(CO2)*
- **Comparison Table (`export_edge.py`):**

| Model Version | Size (KB) | ROC-AUC | F1 Score | Accuracy | CPU Latency (ms/patch) |
|---|---:|---:|---:|---:|---:|
| `pumppulse_fp32.tflite` | 19.36 | 0.6032 | 0.6393 | 0.5083 | 0.296 |
| **`pumppulse_int8.tflite`** | **10.62** | **0.6067** | **0.6389** | **0.5064** | **0.295** |

- **Chosen Model & Trade-off Justification:**
  - Selected **`pumppulse_int8.tflite`** (Full Integer Quantization using 200 representative `train_normal` samples).
  - **45% smaller Flash footprint** (`10.62 KB` vs `19.36 KB`) and **4× smaller activation SRAM** on ESP32 with **zero ROC-AUC loss** (`0.6067` vs `0.6032`).
- *Embed visual:* `artifacts/training_loss.png`

### Slide 4 — Application Evaluation & Hard Cases *(CO3)*
- **Feature Pipeline & Unsupervised Scoring:** Log-Mel (`64×32×1`) → 90th-percentile patch MSE per 10s clip (catches transient fault bursts).
- **Results:**
  - **Pump Test:** `ROC-AUC = 0.6032`, `F1 = 0.6393`, **`Abnormal Recall = 97.37%`** (at threshold `0.0517`).
  - **Fan Phone-Sim (2-Epoch Adaptation):** `ROC-AUC = 0.7111`, `F1 = 0.5798`, `Abnormal Recall = 84.14%` (at threshold `0.0390`).
- **Costliest Error Analysis:**
  - **False Negative (missed fault)** is costlier than False Positive (extra inspection), because an undetected pump fault leads to motor burnout or water outage—justifying our recall-focused threshold (`97.4%` abnormal recall).
- **Hard Cases Handled:**
  - **Silence / Background Gate:** RMS energy check (`< 0.002`) suppresses false alarms during machine idle/silence.
  - **Cross-Machine Domain Shift:** 2-epoch unsupervised fine-tuning adapts pump weights to phone-filtered fan audio.
- *Embed visuals:* `artifacts/roc_and_error_pump.png` & `artifacts/confusion_matrix_pump.png`

### Slide 5 — Embedded Deployment, Live Demo & Next Step *(CO4 & CO5)*
- **Wokwi ESP32-WROOM-32 Evidence (`Chirale_TensorFlowLite`):**
  - `MicroMutableOpResolver<4>`: `Conv2D`, `MaxPool2D`, `ResizeNearestNeighbor`, `Quantize`
  - **Total ESP32 RAM:** `89,476 / 327,680` bytes (`27.3%`) | **Flash:** `354,199 / 1,310,720` bytes (`27.0%`)
  - **Tensor Arena Used:** **`22,948` bytes (`22.41 KB`)** | **Model Flash:** `10,880` bytes
  - **On-Device Latency:** `2388.06 ms` per 1s spectrogram patch
  - **Verified Output:** `NORMAL_PUMP` (`MSE=0.0344` → Green LED) vs `ABNORMAL_PUMP` (`MSE=0.1690` → Red LED + Buzzer)
- **Deployment Failures Fixed:**
  1. Keras 3 `UpSampling2D` dynamic shape flex-op error → replaced with static `Resizing(H, W, interpolation="nearest")`.
  2. `TensorFlowLite_ESP32` GCC 12 `flatbuffers::span` compile error & Wokwi 120s timeout → migrated to `Chirale_TensorFlowLite` + local PlatformIO `.elf` build.
  3. TFLite Micro arena buffer reuse overwriting `input_tensor` after `Invoke()` → computed MSE against preserved `frame_int8` input.
- **Limitations & Next Step:**
  - **Limitation:** Cross-ID unsupervised pump ROC-AUC (`0.6032`) reflects multi-machine variance; 2.39s/frame latency can be optimized.
  - **Next Step:** On-device CMSIS-NN / ESP-NN SIMD acceleration + I2S MEMS microphone (`INMP441`) integration on physical ESP32-WROOM-32.

---

## 3-Minute Project Video Script (~180 Seconds)
- **0:00–0:35 (Problem & Disclosure):** Introduce your allotted title, SDG 6/9, why edge audio monitoring matters, and state upfront that ESP32 deployment is shown via Wokwi simulation.
- **0:35–1:15 (Pipeline & TFLite Optimization):** Show the leak-free workflow, 4,809-param autoencoder, and the FP32 (`19.36 KB`) vs INT8 (`10.62 KB`) benchmark + confusion matrix / ROC plots.
- **1:15–2:05 (Wokwi ESP32 Simulation):** Show your saved Wokwi ESP32 project running: highlight `Arena Used: 22,948 bytes`, `NORMAL_PUMP` (`MSE=0.0344`, Green LED) switching to `ABNORMAL_PUMP` (`MSE=0.1690`, Red LED + Buzzer sound), and briefly mention one deployment fix.
- **2:05–2:45 (Live Streamlit Demo):** Show `http://localhost:8501` playing a test clip (Input vs Reconstructed vs Residual Heatmap) AND testing **Live Microphone** (silence guard + live fan/knock sound).
- **2:45–3:00 (Wrap-up):** Summarize impact, limitations, and the INMP441 + ESP-NN next step.
