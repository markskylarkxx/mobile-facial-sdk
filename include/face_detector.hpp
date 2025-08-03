#ifndef FACE_DETECTOR_HPP
#define FACE_DETECTOR_HPP

#include <opencv2/opencv.hpp>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/kernels/register.h"

class FaceDetector {
public:
    FaceDetector(const std::string& modelPath);
    std::vector<cv::Rect> detectFaces(const cv::Mat& frame);

private:
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;

    int inputHeight, inputWidth;
};

#endif // FACE_DETECTOR_HPP
