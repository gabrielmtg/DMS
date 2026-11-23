#include "pipeline.hpp"
#include <chrono>
#include <iostream>
#include <algorithm>
#include <numeric>

using Clock = std::chrono::high_resolution_clock;

DriverMonitoringPipeline::DriverMonitoringPipeline(const PipelineConfig& cfg)
    : cfg_(cfg), engine_(create_tflite_engine()) {}

bool DriverMonitoringPipeline::init(const std::string& model_path) {
    if (!engine_->init(model_path, cfg_.num_threads)) {
        return false;
    }
    prob_history_.clear();
    return true;
}

void DriverMonitoringPipeline::evaluate_temporal_state(
    const std::vector<float>& current_probs, FrameTelemetry& out_telemetry) {
    
    const int num_classes = static_cast<int>(current_probs.size());
    if (num_classes == 0) return;

    // Atualiza janela deslizante
    prob_history_.push_back(current_probs);
    if (static_cast<int>(prob_history_.size()) > cfg_.history_window) {
        prob_history_.pop_front();
    }

    // Média móvel das probabilidades por classe
    std::vector<float> avg_probs(num_classes, 0.0f);
    for (const auto& frame_probs : prob_history_) {
        for (int c = 0; c < num_classes; ++c) {
            avg_probs[c] += frame_probs[c];
        }
    }
    const float inv_window = 1.0f / static_cast<float>(prob_history_.size());
    for (int c = 0; c < num_classes; ++c) {
        avg_probs[c] *= inv_window;
    }

    // Argmax sobre a média suavizada
    auto max_it = std::max_element(avg_probs.begin(), avg_probs.end());
    out_telemetry.predicted_class = static_cast<int>(std::distance(avg_probs.begin(), max_it));
    out_telemetry.confidence = *max_it;

    // Alerta se a classe dominante NÃO for "direção segura" e passar do threshold
    out_telemetry.is_distracted = (out_telemetry.predicted_class != cfg_.safe_class_index) &&
                                  (out_telemetry.confidence >= cfg_.alert_threshold);
}

bool DriverMonitoringPipeline::process_frame(
    const cv::Mat& bgr_frame, const cv::Rect& face_bbox, FrameTelemetry& out_telemetry) {
    
    if (bgr_frame.empty()) return false;

    auto t0 = Clock::now();
    cv::Mat rgb_crop = get_driver_crop(bgr_frame, face_bbox, cfg_.crop_cfg);
    auto t1 = Clock::now();

    std::vector<float> probs;
    if (!engine_->run(rgb_crop, probs)) {
        return false;
    }
    auto t2 = Clock::now();

    evaluate_temporal_state(probs, out_telemetry);

    out_telemetry.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_telemetry.inference_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out_telemetry.total_ms      = out_telemetry.capture_ms + out_telemetry.preprocess_ms + out_telemetry.inference_ms;

    return true;
}

void DriverMonitoringPipeline::run_video_loop(const std::string& source, bool is_camera_index) {
    cv::VideoCapture cap;
    if (is_camera_index) {
        cap.open(std::stoi(source), cv::CAP_V4L2);
    } else {
        cap.open(source);
    }

    if (!cap.isOpened()) {
        std::cerr << "[Pipeline] Falha ao abrir fonte de video: " << source << "\n";
        return;
    }

    // Força resolução contratada (640x480) quando lendo de câmera física
    if (is_camera_index) {
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    }

    cv::Mat frame;
    // BBox mock centralizado para 640x480 até integrar o MediaPipe
    cv::Rect mock_bbox(220, 140, 200, 200);

    while (true) {
        auto t_cap_start = Clock::now();
        if (!cap.read(frame) || frame.empty()) {
            break; // Fim do vídeo ou desconexão da câmera
        }
        auto t_cap_end = Clock::now();

        FrameTelemetry stats;
        stats.capture_ms = std::chrono::duration<double, std::milli>(t_cap_end - t_cap_start).count();

        if (!process_frame(frame, mock_bbox, stats)) {
            continue;
        }

        std::cout << "Cap: " << stats.capture_ms << "ms | "
                  << "Prep: " << stats.preprocess_ms << "ms | "
                  << "Inf: " << stats.inference_ms << "ms | "
                  << "Classe: " << stats.predicted_class << " (" << stats.confidence << ") "
                  << (stats.is_distracted ? "[ALERTA]" : "[OK]") << "\n";
    }
}