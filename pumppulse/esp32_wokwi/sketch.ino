/*
 * PumpPulse ESP32-WROOM-32 TFLite Micro Firmware (Wokwi Simulation Ready)
 * Demonstrates CO4: MicroMutableOpResolver, tensor_arena, INT8 input quantization,
 * output dequantization, latency measurement, and LED/Buzzer anomaly action.
 */

#include <Arduino.h>
#include <Wire.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "sample_frames.h"

#define LED_GREEN_PIN 25
#define LED_RED_PIN   26
#define BUZZER_PIN    27

// 64 KB Tensor Arena fits comfortably in ESP32-WROOM-32 SRAM (~320 KB usable)
constexpr int kTensorArenaSize = 64 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

void run_inference(const int8_t* frame_int8, const char* label) {
  for (int i = 0; i < 2048; i++) {
    input_tensor->data.int8[i] = frame_int8[i];
  }

  unsigned long t_start = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long latency_us = micros() - t_start;

  if (status != kTfLiteOk) {
    Serial.println("[ERROR] Invoke failed!");
    return;
  }

  float in_scale = input_tensor->params.scale;
  int32_t in_zp = input_tensor->params.zero_point;
  float out_scale = output_tensor->params.scale;
  int32_t out_zp = output_tensor->params.zero_point;

  double mse_sum = 0.0;
  for (int i = 0; i < 2048; i++) {
    // Use frame_int8[i] (not input_tensor->data.int8[i]) because TFLite Micro
    // may reuse the input tensor's arena buffer for intermediate layers during Invoke().
    float x_in = (static_cast<float>(frame_int8[i]) - in_zp) * in_scale;
    float x_out = (static_cast<float>(output_tensor->data.int8[i]) - out_zp) * out_scale;
    double diff = static_cast<double>(x_in - x_out);
    mse_sum += diff * diff;
  }
  float mse = static_cast<float>(mse_sum / 2048.0);
  bool is_anomaly = mse >= PUMPPULSE_MSE_THRESHOLD;

  Serial.print("[PumpPulse] Sample=");
  Serial.print(label);
  Serial.print(" | MSE=");
  Serial.print(mse, 4);
  Serial.print(" | Thr=");
  Serial.print(PUMPPULSE_MSE_THRESHOLD, 4);
  Serial.print(" | Latency=");
  Serial.print(latency_us / 1000.0f, 2);
  Serial.print(" ms | Status=");
  Serial.println(is_anomaly ? "ANOMALY DETECTED" : "NORMAL");

  if (is_anomaly) {
    digitalWrite(LED_GREEN_PIN, LOW);
    digitalWrite(LED_RED_PIN, HIGH);
    tone(BUZZER_PIN, 1000, 400);
  } else {
    digitalWrite(LED_RED_PIN, LOW);
    digitalWrite(LED_GREEN_PIN, HIGH);
    noTone(BUZZER_PIN);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_GREEN_PIN, OUTPUT);
  pinMode(LED_RED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  model = tflite::GetModel(pumppulse_int8_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] Model schema mismatch!");
    while (1) delay(1000);
  }

  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddResizeNearestNeighbor();
  resolver.AddQuantize();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors failed!");
    while (1) delay(1000);
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  Serial.println("=== PumpPulse ESP32 TFLite Micro Ready ===");
  Serial.print("Model Flash (bytes): ");
  Serial.println(pumppulse_int8_tflite_len);
  Serial.print("Arena Used (bytes) : ");
  Serial.println(interpreter->arena_used_bytes());
}

void loop() {
  run_inference(sample_normal_frame, "NORMAL_PUMP");
  delay(3000);
  run_inference(sample_abnormal_frame, "ABNORMAL_PUMP");
  delay(3000);
}
