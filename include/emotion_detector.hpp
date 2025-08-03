#ifndef EMOTION_DETECTOR_HPP
#define EMOTION_DETECTOR_HPP

#include <string>
#include <opencv2/opencv.hpp>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/kernels/register.h"

class EmotionDetector {
public:
    EmotionDetector(const std::string& modelPath);
    std::string detectEmotion(const cv::Mat& face);

private:
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;
    int inputHeight, inputWidth;
    std::vector<std::string> emotionLabels = { "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral" };
};

#endif // EMOTION_DETECTOR_HPP
