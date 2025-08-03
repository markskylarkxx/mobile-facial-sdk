#include "liveness_detector.hpp"

LivenessDetector::LivenessDetector(const std::string& modelPath) {
    model = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model) throw std::runtime_error("Failed to load liveness model");

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    interpreter->AllocateTensors();

    auto input = interpreter->tensor(interpreter->inputs()[0]);
    inputHeight = input->dims->data[1];
    inputWidth = input->dims->data[2];
}

bool LivenessDetector::isLive(const cv::Mat& face) {
    cv::Mat resized;
    cv::resize(face, resized, cv::Size(inputWidth, inputHeight));
    resized.convertTo(resized, CV_32FC3, 1.0f / 255.0f);

    float* input = interpreter->typed_input_tensor<float>(0);
    std::memcpy(input, resized.data, sizeof(float) * inputHeight * inputWidth * 3);

    interpreter->Invoke();

    float* output = interpreter->typed_output_tensor<float>(0);
    return output[0] > 0.5f;  // Assumes binary classification (live vs spoof)
}
