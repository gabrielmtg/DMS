#include "pipeline.hpp"
#include "mjpeg_server.hpp"
#include <chrono>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdio>

using Clock = std::chrono::high_resolution_clock;

DriverMonitoringPipeline::DriverMonitoringPipeline(const PipelineConfig& cfg)
    : cfg_(cfg),
      tracker_(std::make_unique<FaceTracker>()),
      engine_(create_tflite_engine()) {}

bool DriverMonitoringPipeline::init(const std::string& classifier_model_path) {
    if (!tracker_->init(cfg_.detector_model_path, cfg_.landmarks_model_path, cfg_.num_threads)) {
        return false;
    }
    if (!engine_->init(classifier_model_path, cfg_.num_threads)) {
        return false;
    }
    prob_history_.clear();
    return true;
}

void DriverMonitoringPipeline::evaluate_temporal_state(
    const std::vector<float>& current_probs, FrameTelemetry& out_telemetry) {
    
    const int num_classes = static_cast<int>(current_probs.size());
    if (num_classes == 0) return;

    prob_history_.push_back(current_probs);
    if (static_cast<int>(prob_history_.size()) > cfg_.history_window) {
        prob_history_.pop_front();
    }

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

    auto max_it = std::max_element(avg_probs.begin(), avg_probs.end());
    out_telemetry.predicted_class = static_cast<int>(std::distance(avg_probs.begin(), max_it));
    out_telemetry.confidence = *max_it;

    out_telemetry.is_distracted = (out_telemetry.predicted_class != cfg_.safe_class_index) &&
                                  (out_telemetry.confidence >= cfg_.alert_threshold);
}

bool DriverMonitoringPipeline::process_frame(
    const cv::Mat& bgr_frame, FrameTelemetry& out_telemetry, FaceTrackingResult* out_face) {
    
    if (bgr_frame.empty()) return false;

    auto t0 = Clock::now();
    FaceTrackingResult face = tracker_->track(bgr_frame);
    auto t1 = Clock::now();

    if (out_face) {
        *out_face = face;
    }

    out_telemetry.tracking_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_telemetry.face_detected = face.face_found;

    if (!face.face_found) {
        prob_history_.clear();
        out_telemetry.total_ms = out_telemetry.capture_ms + out_telemetry.tracking_ms;
        return true;
    }

    cv::Mat rgb_crop = get_driver_crop(bgr_frame, face.landmarks_bbox, cfg_.crop_cfg);
    auto t2 = Clock::now();

    std::vector<float> probs;
    if (!engine_->run(rgb_crop, probs)) {
        return false;
    }
    auto t3 = Clock::now();

    evaluate_temporal_state(probs, out_telemetry);

    out_telemetry.preprocess_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out_telemetry.inference_ms  = std::chrono::duration<double, std::milli>(t3 - t2).count();
    out_telemetry.total_ms      = out_telemetry.capture_ms + out_telemetry.tracking_ms +
                                  out_telemetry.preprocess_ms + out_telemetry.inference_ms;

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

    if (is_camera_index) {
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    }

    MjpegServer streamer(cfg_.stream_port);
    if (cfg_.enable_stream) {
        if (streamer.start()) {
            std::cout << "[Stream] Preview ativo em http://<IP_DO_RPI>:" << cfg_.stream_port << "\n";
        } else {
            std::cerr << "[Stream] Falha ao abrir porta " << cfg_.stream_port << "\n";
        }
    }

    cv::Mat frame;

    while (true) {
        auto t_cap_start = Clock::now();
        if (!cap.read(frame) || frame.empty()) {
            break;
        }
        auto t_cap_end = Clock::now();

        FrameTelemetry stats;
        stats.capture_ms = std::chrono::duration<double, std::milli>(t_cap_end - t_cap_start).count();

        FaceTrackingResult face;
        if (!process_frame(frame, stats, &face)) {
            continue;
        }

        if (stats.face_detected) {
            std::cout << "Cap: " << stats.capture_ms << "ms | "
                      << "Track: " << stats.tracking_ms << "ms | "
                      << "Prep: " << stats.preprocess_ms << "ms | "
                      << "Inf: " << stats.inference_ms << "ms | "
                      << "Classe: " << stats.predicted_class << " (" << stats.confidence << ") "
                      << (stats.is_distracted ? "[ALERTA]" : "[OK]") << "\n";
        } else {
            std::cout << "Cap: " << stats.capture_ms << "ms | "
                      << "Track: " << stats.tracking_ms << "ms | "
                      << "[SEM ROSTO]\n";
        }

        if (cfg_.enable_stream) {
            cv::Mat vis = frame.clone();

            if (stats.face_detected) {
                for (const auto& pt : face.landmarks) {
                    cv::circle(vis, pt, 1, cv::Scalar(255, 220, 0), -1);
                }

                cv::rectangle(vis, face.landmarks_bbox, cv::Scalar(255, 180, 0), 2);

                float s = std::max(face.landmarks_bbox.width, face.landmarks_bbox.height);
                float new_s = s * cfg_.crop_cfg.scale;
                float cx = face.landmarks_bbox.x + face.landmarks_bbox.width / 2.0f;
                float cy = face.landmarks_bbox.y + face.landmarks_bbox.height / 2.0f + cfg_.crop_cfg.shift_y * s;
                cv::Rect crop_rect(
                    std::round(cx - new_s / 2.0f),
                    std::round(cy - new_s / 2.0f),
                    std::round(new_s),
                    std::round(new_s)
                );
                cv::Scalar color = stats.is_distracted ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 220, 0);
                cv::rectangle(vis, crop_rect, color, 2);

                char hud[160];
                std::snprintf(hud, sizeof(hud), "Classe %d (%.2f) %s | Track: %.1fms | Inf: %.1fms",
                              stats.predicted_class, stats.confidence,
                              stats.is_distracted ? "[ALERTA]" : "[OK]",
                              stats.tracking_ms, stats.inference_ms);
                cv::putText(vis, hud, cv::Point(15, 30), cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2);
            } else {
                cv::putText(vis, "SEM ROSTO DETECTADO", cv::Point(15, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 165, 255), 2);
            }

            streamer.publish(vis);
        }
    }
}
