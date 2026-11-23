#pragma once
#include "preprocessor.hpp"
#include "engine.hpp"
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>
#include <vector>
#include <deque>

struct PipelineConfig {
    CropConfig crop_cfg;
    int num_threads = 3;
    int history_window = 5;          // Suavização sobre os últimos 5 frames
    float alert_threshold = 0.75f;   // Probabilidade mínima para considerar distração
    int safe_class_index = 0;        // Índice da classe "Dirigindo normalmente" (ajustar com Gabriel)
};

struct FrameTelemetry {
    double capture_ms = 0.0;
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double total_ms = 0.0;
    int predicted_class = -1;
    float confidence = 0.0f;
    bool is_distracted = false;
};

class DriverMonitoringPipeline {
private:
    PipelineConfig cfg_;
    std::unique_ptr<InferenceEngine> engine_;
    std::deque<std::vector<float>> prob_history_;

    // Calcula a média das probabilidades na janela deslizante e decide o estado
    void evaluate_temporal_state(const std::vector<float>& current_probs, FrameTelemetry& out_telemetry);

public:
    explicit DriverMonitoringPipeline(const PipelineConfig& cfg = PipelineConfig());

    // Carrega o modelo no motor interno
    bool init(const std::string& model_path);

    // Processa um único frame já capturado (útil para integração externa ou testes)
    bool process_frame(const cv::Mat& bgr_frame, const cv::Rect& face_bbox, FrameTelemetry& out_telemetry);

    // Roda o loop contínuo lendo direto de uma câmera (device_id) ou vídeo (file_path)
    void run_video_loop(const std::string& source, bool is_camera_index = false);
};