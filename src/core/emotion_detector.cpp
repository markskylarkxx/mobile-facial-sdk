#include "emotion_detector.hpp"

EmotionDetector::EmotionDetector(const std::string& modelPath) {
    model = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model) throw std::runtime_error("Failed to load emotion model");

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    interpreter->AllocateTensors();

    auto input = interpreter->tensor(interpreter->inputs()[0]);
    inputHeight = input->dims->data[1];
    inputWidth = input->dims->data[2];
}

std::string EmotionDetector::detectEmotion(const cv::Mat& face) {
    cv::Mat resized;
    cv::resize(face, resized, cv::Size(inputWidth, inputHeight));
    resized.convertTo(resized, CV_32FC1, 1.0f / 255.0f);

    float* input = interpreter->typed_input_tensor<float>(0);
    std::memcpy(input, resized.data, sizeof(float) * inputHeight * inputWidth);

    interpreter->Invoke();

    float* output = interpreter->typed_output_tensor<float>(0);
    int maxIdx = std::max_element(output, output + emotionLabels.size()) - output;

    return emotionLabels[maxIdx];
}
