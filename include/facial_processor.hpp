#ifndef FACIAL_PROCESSOR_HPP
#define FACIAL_PROCESSOR_HPP

#include "face_detector.hpp"
#include "emotion_detector.hpp"
#include "liveness_detector.hpp"

class FacialProcessor {
public:
    struct Result {
        cv::Rect face;
        std::string emotion;
        bool isLive;
    };
    
    FacialProcessor(const std::string& faceModelPath,
                   const std::string& emotionModelPath,
                   const std::string& livenessModelPath);
    
    Result processFrame(const cv::Mat& frame);

private:
    FaceDetector faceDetector;
    EmotionDetector emotionDetector;
    LivenessDetector livenessDetector;
};

#endif