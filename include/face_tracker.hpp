#pragma once
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include <vector>

struct FaceTrackingResult {
    bool face_found = false;
    cv::Rect landmarks_bbox;
    std::vector<cv::Point2f> landmarks;
    float face_presence = 0.0f;
};

class FaceTracker {
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    FaceTracker();
    ~FaceTracker();

    bool init(const std::string& detector_model_path,
              const std::string& landmarks_model_path,
              int num_threads = 3);

    FaceTrackingResult track(const cv::Mat& bgr_frame);
    void reset();
};
