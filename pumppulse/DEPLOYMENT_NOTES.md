# PumpPulse Deployment & Troubleshooting Notes (for CO4 & Viva)

## Failures Seen & How They Were Fixed (Q1(d)(iii))

1. **Dynamic Spatial Shapes During TFLite Conversion (`UpSampling2D` -> `tf.Conv2D` Flex Op Error)**
   - **Failure:** Exporting the Keras 3 model with `UpSampling2D` produced dynamic `?` spatial dimensions, causing `TFLiteConverter` to fail with `'tf.Conv2D' op is neither a custom op nor a flex op`.
   - **Fix:** Replaced `UpSampling2D` with static `tf.keras.layers.Resizing(H, W, interpolation="nearest")`, which lowers cleanly to native `RESIZE_NEAREST_NEIGHBOR` under `TFLITE_BUILTINS_INT8`.

2. **ESP32 Arduino Core 3.x / GCC 12 Compile Failure (`TensorFlowLite_ESP32`) & Wokwi 120s Cloud Build Timeout**
   - **Failure:** Compiling with `TensorFlowLite_ESP32` in Wokwi failed at `flatbuffers/stl_emulation.h:386` (`error: assignment of read-only member 'flatbuffers::span<T, Extent>::count_'`). Switching to `Chirale_TensorFlowLite` fixed the C++20 error, but Wokwi's free-tier cloud compiler hit its 120-second timeout compiling TFLite Micro from scratch.
   - **Fix:** Migrated to `Chirale_TensorFlowLite` (with `#include <Wire.h>` and 4-arg `MicroInterpreter`) and compiled locally using PlatformIO (`espressif32`), then uploaded the compiled `firmware.elf` directly into Wokwi.

3. **TFLite Micro Arena Buffer Reuse Overwriting `input_tensor` After `Invoke()`**
   - **Failure:** Reading `input_tensor->data.int8[i]` *after* `interpreter->Invoke()` returned corrupted/reused intermediate arena values, causing MSE to read `~0.002` for both normal and abnormal frames.
   - **Fix:** Computed reconstruction MSE against the preserved `frame_int8[i]` input buffer instead of `input_tensor->data.int8[i]` after `Invoke()`.

## Wokwi ESP32-WROOM-32 Runtime Evidence (Q1(d)(ii))
- **Op Resolver:** `MicroMutableOpResolver<4>` (`Conv2D`, `MaxPool2D`, `ResizeNearestNeighbor`, `Quantize`)
- **Total ESP32 RAM:** `89,476 / 327,680` bytes (`27.3%`, including 64 KB `tensor_arena`)
- **Total ESP32 Flash:** `354,199 / 1,310,720` bytes (`27.0%`, including `10,880`-byte INT8 `.tflite` model)
- **Tensor Arena Used:** `22,948` bytes (`22.41 KB`) out of `65,536` bytes (`64 KB`) allocated
- **On-Device Latency:** `2388.06 ms` per `(64, 32, 1)` spectrogram patch on simulated 240 MHz ESP32-WROOM-32
- **Verified Wokwi Inference:**
  - `NORMAL_PUMP`: `MSE = 0.0344` (`< 0.0517`) → `Status = NORMAL` (Green LED)
  - `ABNORMAL_PUMP`: `MSE = 0.1690` (`>= 0.0517`) → `Status = ANOMALY DETECTED` (Red LED + Buzzer)
