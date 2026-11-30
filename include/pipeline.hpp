#pragma once
#include "preprocessor.hpp"
#include "engine.hpp"
#include "face_tracker.hpp"
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include <vector>
#include <deque>

struct PipelineConfig {
    CropConfig crop_cfg;
    std::string detector_model_path = "models/face_detector.tflite";
    std::string landmarks_model_path = "models/face_landmarks_detector.tflite";
    int num_threads = 3;
    int history_window = 5;
    float alert_threshold = 0.75f;
    int safe_class_index = 0;
    bool enable_stream = false;
    int stream_port = 8080;
};

struct FrameTelemetry {
    double capture_ms = 0.0;
    double tracking_ms = 0.0;
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double total_ms = 0.0;
    bool face_detected = false;
    int predicted_class = -1;
    float confidence = 0.0f;
    bool is_distracted = false;
};

class DriverMonitoringPipeline {
private:
    PipelineConfig cfg_;
    std::unique_ptr<FaceTracker> tracker_;
    std::unique_ptr<InferenceEngine> engine_;
    std::deque<std::vector<float>> prob_history_;

    void evaluate_temporal_state(const std::vector<float>& current_probs, FrameTelemetry& out_telemetry);

public:
    explicit DriverMonitoringPipeline(const PipelineConfig& cfg = PipelineConfig());

    bool init(const std::string& classifier_model_path);
    bool process_frame(const cv::Mat& bgr_frame, FrameTelemetry& out_telemetry, FaceTrackingResult* out_face = nullptr);
    void run_video_loop(const std::string& source, bool is_camera_index = false);
};
