#include "face_detector.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    try {
        FaceDetector detector("models/face_detection.tflite");

        // Load test image
        cv::Mat image = cv::imread("test_images/face.jpeg");
        if (image.empty()) {
            std::cerr << "Failed to load test image." << std::endl;
            return 1;
        }

        // Run detection
        std::vector<cv::Rect> faces = detector.detectFaces(image);
        std::cout << "Detected " << faces.size() << " face(s)." << std::endl;

        for (size_t i = 0; i < faces.size(); ++i) {
            cv::rectangle(image, faces[i], cv::Scalar(0, 255, 0), 2);
        }

        // Show result
        cv::imshow("Detected Faces", image);
        cv::waitKey(0);

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}
