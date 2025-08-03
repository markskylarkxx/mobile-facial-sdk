#include "facial_processor.hpp"
#include <opencv2/opencv.hpp>

FacialProcessor::FacialProcessor(
    const std::string& faceModelPath,
    const std::string& emotionModelPath,
    const std::string& livenessModelPath)
    : faceDetector(faceModelPath),
      emotionDetector(emotionModelPath),
      livenessDetector(livenessModelPath) {}

FacialProcessor::Result FacialProcessor::processFrame(const cv::Mat& frame) {
    Result result;
    auto faces = faceDetector.detectFaces(frame);
    
    if (!faces.empty()) {
        result.face = faces[0]; // Use first face found
        cv::Mat faceROI = frame(result.face);
        result.emotion = emotionDetector.detectEmotion(faceROI);
        result.isLive = livenessDetector.isLive(faceROI);
    }
    
    return result;
}