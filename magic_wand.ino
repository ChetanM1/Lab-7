/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0
==============================================================================*/

#include <TensorFlowLite.h>

// Must be defined BEFORE imu_provider.h so the IMU code uses Rev2 settings
#define NANO33_BLE_REV2

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

#include "magic_wand_model_data.h"
#include "rasterize_stroke.h"
#include "imu_provider.h"

#define BLE_SENSE_UUID(val) ("4798e0f2-" val "-4d68-af64-8a8f5258404e")

namespace {

  const int VERSION = 0x00000000;

  // Constants for image rasterization
  constexpr int raster_width = 32;
  constexpr int raster_height = 32;
  constexpr int raster_channels = 3;
  constexpr int raster_byte_count = raster_height * raster_width * raster_channels;
  int8_t raster_buffer[raster_byte_count];

  // BLE settings
  BLEService service(BLE_SENSE_UUID("0000"));
  BLECharacteristic strokeCharacteristic(BLE_SENSE_UUID("300a"), BLERead, stroke_struct_byte_count);

  // String to calculate the local and device name
  String name;

  // Increased from 30 KB to 80 KB to prevent AllocateTensors / Invoke failure
  constexpr int kTensorArenaSize = 80 * 1024;
  uint8_t tensor_arena[kTensorArenaSize];

  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;

  // Update these if your dataset labels change
  constexpr int label_count = 10;
  const char* labels[label_count] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};

}  // namespace

void setup() {
  // Start serial
  Serial.begin(9600);
  while (!Serial);
  delay(1000);

  Serial.println("Started");

  // Start IMU
  Serial.println("Starting IMU...");
  if (!IMU.begin()) {
    Serial.println("Failed to initialize IMU!");
    while (1);
  }
  Serial.println("IMU OK");

  Serial.println("Running SetupIMU...");
  SetupIMU();
  Serial.println("SetupIMU OK");

  // Start BLE
  Serial.println("Starting BLE...");
  if (!BLE.begin()) {
    Serial.println("Failed to initialize BLE!");
    while (1);
  }
  Serial.println("BLE OK");

  String address = BLE.address();

  // Output BLE settings over Serial
  Serial.print("address = ");
  Serial.println(address);

  address.toUpperCase();

  name = "BLESense-";
  name += address[address.length() - 5];
  name += address[address.length() - 4];
  name += address[address.length() - 2];
  name += address[address.length() - 1];

  Serial.print("name = ");
  Serial.println(name);

  BLE.setLocalName(name.c_str());
  BLE.setDeviceName(name.c_str());
  BLE.setAdvertisedService(service);

  service.addCharacteristic(strokeCharacteristic);

  BLE.addService(service);
  BLE.advertise();

  Serial.println("BLE advertising started");

  // Set up logging
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  // Load model
  Serial.println("Loading model...");
  model = tflite::GetModel(g_magic_wand_model_data);

  if (model->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                         "Model provided is schema version %d not equal "
                         "to supported version %d.",
                         model->version(), TFLITE_SCHEMA_VERSION);
    while (1);
  }
  Serial.println("Model OK");

  // Pull in only the operation implementations needed by the baseline model
  static tflite::MicroMutableOpResolver<4> micro_op_resolver;
  micro_op_resolver.AddConv2D();
  micro_op_resolver.AddMean();
  micro_op_resolver.AddFullyConnected();
  micro_op_resolver.AddSoftmax();

  // Build interpreter
  static tflite::MicroInterpreter static_interpreter(
      model, micro_op_resolver, tensor_arena, kTensorArenaSize, error_reporter);

  interpreter = &static_interpreter;

  // Allocate memory
  Serial.println("Allocating tensors...");
  TfLiteStatus allocate_status = interpreter->AllocateTensors();

  if (allocate_status != kTfLiteOk) {
    Serial.println("AllocateTensors() failed");
    while (1);
  }

  Serial.println("AllocateTensors() OK");

  // Check model input settings
  TfLiteTensor* model_input = interpreter->input(0);

  if ((model_input->dims->size != 4) ||
      (model_input->dims->data[0] != 1) ||
      (model_input->dims->data[1] != raster_height) ||
      (model_input->dims->data[2] != raster_width) ||
      (model_input->dims->data[3] != raster_channels) ||
      (model_input->type != kTfLiteInt8)) {
    TF_LITE_REPORT_ERROR(error_reporter, "Bad input tensor parameters in model");
    while (1);
  }

  Serial.println("Input tensor OK");

  // Check model output settings
  TfLiteTensor* model_output = interpreter->output(0);

  if ((model_output->dims->size != 2) ||
      (model_output->dims->data[0] != 1) ||
      (model_output->dims->data[1] != label_count) ||
      (model_output->type != kTfLiteInt8)) {
    TF_LITE_REPORT_ERROR(error_reporter, "Bad output tensor parameters in model");
    while (1);
  }

  Serial.println("Output tensor OK");
  Serial.println("Setup complete. Draw a gesture, then stop moving.");
}

void loop() {
  BLEDevice central = BLE.central();

  // If a central is connected to the peripheral
  static bool was_connected_last = false;

  if (central && !was_connected_last) {
    Serial.print("Connected to central: ");
    Serial.println(central.address());
  }

  was_connected_last = central;

  // Make sure IMU data is available
  const bool data_available = IMU.accelerationAvailable() || IMU.gyroscopeAvailable();

  if (!data_available) {
    return;
  }

  int accelerometer_samples_read;
  int gyroscope_samples_read;

  ReadAccelerometerAndGyroscope(&accelerometer_samples_read, &gyroscope_samples_read);

  // Parse and process IMU data
  bool done_just_triggered = false;

  if (gyroscope_samples_read > 0) {
    EstimateGyroscopeDrift(current_gyroscope_drift);
    UpdateOrientation(gyroscope_samples_read, current_gravity, current_gyroscope_drift);
    UpdateStroke(gyroscope_samples_read, &done_just_triggered);

    if (central && central.connected()) {
      strokeCharacteristic.writeValue(stroke_struct_buffer, stroke_struct_byte_count);
    }
  }

  if (accelerometer_samples_read > 0) {
    EstimateGravityDirection(current_gravity);
    UpdateVelocity(accelerometer_samples_read, current_gravity);
  }

  // Wait for a gesture to be completed
  if (done_just_triggered) {
    Serial.println("Gesture detected");

    // Rasterize the gesture
    RasterizeStroke(stroke_points,
                    *stroke_transmit_length,
                    0.6f,
                    0.6f,
                    raster_width,
                    raster_height,
                    raster_buffer);

    for (int y = 0; y < raster_height; ++y) {
      char line[raster_width + 1];

      for (int x = 0; x < raster_width; ++x) {
        const int8_t* pixel = &raster_buffer[(y * raster_width * raster_channels) + (x * raster_channels)];

        const int8_t red = pixel[0];
        const int8_t green = pixel[1];
        const int8_t blue = pixel[2];

        char output;

        if ((red > -128) || (green > -128) || (blue > -128)) {
          output = '#';
        } else {
          output = '.';
        }

        line[x] = output;
      }

      line[raster_width] = 0;
      Serial.println(line);
    }

    // Pass rasterized image to the model
    TfLiteTensor* model_input = interpreter->input(0);

    for (int i = 0; i < raster_byte_count; ++i) {
      model_input->data.int8[i] = raster_buffer[i];
    }

    Serial.println("Running inference...");

    TfLiteStatus invoke_status = interpreter->Invoke();

    if (invoke_status != kTfLiteOk) {
      TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed");
      return;
    }

    TfLiteTensor* output = interpreter->output(0);

    // Parse model output
    int8_t max_score;
    int max_index = 0;

    for (int i = 0; i < label_count; ++i) {
      const int8_t score = output->data.int8[i];

      if ((i == 0) || (score > max_score)) {
        max_score = score;
        max_index = i;
      }
    }

    TF_LITE_REPORT_ERROR(error_reporter, "Found %s (%d)", labels[max_index], max_score);
  }
}
