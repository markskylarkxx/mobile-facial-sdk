#include "face_detector.hpp"
#include <iostream>
#include <vector>

// Constructor remains the same, it correctly loads the model.
FaceDetector::FaceDetector(const std::string& modelPath) {
    model = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model) {
        throw std::runtime_error("Failed to load face detection model: " + modelPath);
    }

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    
    // Allocate tensors. Check for success.
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        throw std::runtime_error("Failed to allocate tensors for face detection model.");
    }

    auto input = interpreter->tensor(interpreter->inputs()[0]);
    if (input->dims->size < 4) {
        throw std::runtime_error("Invalid input tensor dimensions for face detection model.");
    }
    inputHeight = input->dims->data[1];
    inputWidth = input->dims->data[2];
}

std::vector<cv::Rect> FaceDetector::detectFaces(const cv::Mat& frame) {
    // Check if the interpreter is ready
    if (!interpreter) {
        return {};
    }

    // Prepare input tensor
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(inputWidth, inputHeight));
    
    // Most face detection models expect floating point input in the range [0, 1]
    cv::Mat floatInput;
    resized.convertTo(floatInput, CV_32FC3, 1.0f / 255.0f);

    float* input = interpreter->typed_input_tensor<float>(0);
    std::memcpy(input, floatInput.data, floatInput.total() * floatInput.elemSize());

    // Run inference
    if (interpreter->Invoke() != kTfLiteOk) {
        std::cerr << "Error invoking face detection interpreter." << std::endl;
        return {};
    }

    // --- Process Output Tensors ---
    std::vector<cv::Rect> faces;

    // Get output tensors. The exact index and format depend on your specific TFLite model.
    // Common format:
    // Output 0: Bounding boxes (e.g., [1, N, 4])
    // Output 1: Scores (e.g., [1, N])
    const int num_detections = interpreter->tensor(interpreter->outputs()[0])->dims->data[1];
    float* boundingBoxes = interpreter->typed_output_tensor<float>(0);
    float* scores = interpreter->typed_output_tensor<float>(1);

    // Confidence threshold for filtering detections
    const float confidenceThreshold = 0.5f;

    for (int i = 0; i < num_detections; ++i) {
        if (scores[i] > confidenceThreshold) {
            // Get bounding box coordinates from output tensor
            // TFLite models often output normalized coordinates (0.0 to 1.0)
            // The order is typically [ymin, xmin, ymax, xmax]
            float ymin = boundingBoxes[i * 4 + 0];
            float xmin = boundingBoxes[i * 4 + 1];
            float ymax = boundingBoxes[i * 4 + 2];
            float xmax = boundingBoxes[i * 4 + 3];

            // Convert normalized coordinates to absolute pixel coordinates
            int x1 = static_cast<int>(xmin * frame.cols);
            int y1 = static_cast<int>(ymin * frame.rows);
            int x2 = static_cast<int>(xmax * frame.cols);
            int y2 = static_cast<int>(ymax * frame.rows);

            // Create a cv::Rect and add it to the vector
            cv::Rect faceRect(x1, y1, x2 - x1, y2 - y1);
            faces.push_back(faceRect);
        }
    }

    return faces;
}