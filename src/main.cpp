#include "face_detector.hpp"
#include "emotion_detector.hpp"
#include "liveness_detector.hpp"
#include <opencv2/opencv.hpp>

int main() {
    FaceDetector faceDetector("models/face_detection.tflite");
    EmotionDetector emotionDetector("models/emotion_model.tflite");
    LivenessDetector livenessDetector("models/liveness_model.tflite");

    cv::VideoCapture cap(0);
    if (!cap.isOpened()) return -1;

    cv::Mat frame;
    while (cap.read(frame)) {
        auto faces = faceDetector.detectFaces(frame);
        for (const auto& rect : faces) {
            cv::Mat faceROI = frame(rect);
            std::string emotion = emotionDetector.detectEmotion(faceROI);
            bool live = livenessDetector.isLive(faceROI);

            cv::rectangle(frame, rect, live ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 2);
            cv::putText(frame, emotion + (live ? " (Live)" : " (Spoof)"), rect.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,255));
        }

        cv::imshow("Facial SDK", frame);
        if (cv::waitKey(1) == 27) break; // ESC to quit
    }

    return 0;
}
