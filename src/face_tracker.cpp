#include "face_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"

namespace {

struct Anchor {
    float x_center;
    float y_center;
};

struct Detection {
    float score;
    float ymin, xmin, ymax, xmax;
    cv::Point2f right_eye;
    cv::Point2f left_eye;
};

struct RotatedRoi {
    float cx;
    float cy;
    float size;
    float rotation;
};

std::vector<Anchor> generate_blazeface_anchors() {
    std::vector<Anchor> anchors;
    anchors.reserve(896);

    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            float xc = (x + 0.5f) / 16.0f;
            float yc = (y + 0.5f) / 16.0f;
            anchors.push_back({xc, yc});
            anchors.push_back({xc, yc});
        }
    }
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float xc = (x + 0.5f) / 8.0f;
            float yc = (y + 0.5f) / 8.0f;
            for (int a = 0; a < 6; ++a) {
                anchors.push_back({xc, yc});
            }
        }
    }
    return anchors;
}

inline float sigmoid(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

float compute_iou(const Detection& a, const Detection& b) {
    float inter_xmin = std::max(a.xmin, b.xmin);
    float inter_ymin = std::max(a.ymin, b.ymin);
    float inter_xmax = std::min(a.xmax, b.xmax);
    float inter_ymax = std::min(a.ymax, b.ymax);

    float inter_w = std::max(0.0f, inter_xmax - inter_xmin);
    float inter_h = std::max(0.0f, inter_ymax - inter_ymin);
    float inter_area = inter_w * inter_h;

    float area_a = (a.xmax - a.xmin) * (a.ymax - a.ymin);
    float area_b = (b.xmax - b.xmin) * (b.ymax - b.ymin);
    float union_area = area_a + area_b - inter_area;

    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

struct TFLiteRunner {
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;
    TfLiteDelegate* delegate = nullptr;

    ~TFLiteRunner() {
        interpreter.reset();
        if (delegate) {
            TfLiteXNNPackDelegateDelete(delegate);
            delegate = nullptr;
        }
    }

    bool init(const std::string& path, int num_threads) {
        model = tflite::FlatBufferModel::BuildFromFile(path.c_str());
        if (!model) {
            std::cerr << "[FaceTracker] Erro ao carregar modelo: " << path << "\n";
            return false;
        }

        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder(*model, resolver)(&interpreter);
        if (!interpreter) {
            std::cerr << "[FaceTracker] Erro ao criar Interpreter para: " << path << "\n";
            return false;
        }

        TfLiteXNNPackDelegateOptions opts = TfLiteXNNPackDelegateOptionsDefault();
        opts.num_threads = num_threads;
        delegate = TfLiteXNNPackDelegateCreate(&opts);

        if (interpreter->ModifyGraphWithDelegate(delegate) != kTfLiteOk) {
            std::cerr << "[FaceTracker] Falha XNNPACK em: " << path << "\n";
            return false;
        }

        if (interpreter->AllocateTensors() != kTfLiteOk) {
            std::cerr << "[FaceTracker] Falha AllocateTensors em: " << path << "\n";
            return false;
        }
        return true;
    }
};

} // namespace

struct FaceTracker::Impl {
    TFLiteRunner detector;
    TFLiteRunner landmarker;
    std::vector<Anchor> anchors;

    bool has_tracked_roi = false;
    RotatedRoi current_roi{};

    Impl() : anchors(generate_blazeface_anchors()) {}

    bool detect_face(const cv::Mat& bgr_frame, RotatedRoi& out_roi) {
        const int orig_w = bgr_frame.cols;
        const int orig_h = bgr_frame.rows;
        const int max_dim = std::max(orig_w, orig_h);

        int pad_x = (max_dim - orig_w) / 2;
        int pad_y = (max_dim - orig_h) / 2;

        cv::Mat padded;
        cv::copyMakeBorder(bgr_frame, padded,
                           pad_y, max_dim - orig_h - pad_y,
                           pad_x, max_dim - orig_w - pad_x,
                           cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        cv::Mat resized, rgb;
        cv::resize(padded, resized, cv::Size(128, 128), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

        float* input_ptr = detector.interpreter->typed_input_tensor<float>(0);
        const uint8_t* src_ptr = rgb.ptr<uint8_t>();
        const int total_elems = 128 * 128 * 3;
        for (int i = 0; i < total_elems; ++i) {
            input_ptr[i] = (static_cast<float>(src_ptr[i]) - 127.5f) / 127.5f;
        }

        if (detector.interpreter->Invoke() != kTfLiteOk) {
            return false;
        }

        const float* raw_boxes = nullptr;
        const float* raw_scores = nullptr;
        for (int out_idx : detector.interpreter->outputs()) {
            TfLiteTensor* t = detector.interpreter->tensor(out_idx);
            if (t->dims->size == 3 && t->dims->data[2] == 16) {
                raw_boxes = detector.interpreter->typed_tensor<float>(out_idx);
            } else if (t->dims->size == 3 && t->dims->data[2] == 1) {
                raw_scores = detector.interpreter->typed_tensor<float>(out_idx);
            }
        }
        if (!raw_boxes || !raw_scores) return false;

        std::vector<Detection> candidates;
        const float score_thresh = 0.50f;

        for (int i = 0; i < 896; ++i) {
            float score = sigmoid(raw_scores[i]);
            if (score < score_thresh) continue;

            const float* b = raw_boxes + i * 16;
            float cx = b[0] / 128.0f + anchors[i].x_center;
            float cy = b[1] / 128.0f + anchors[i].y_center;
            float w  = b[2] / 128.0f;
            float h  = b[3] / 128.0f;

            Detection det;
            det.score = score;
            det.xmin = cx - w * 0.5f;
            det.ymin = cy - h * 0.5f;
            det.xmax = cx + w * 0.5f;
            det.ymax = cy + h * 0.5f;

            det.right_eye.x = b[4] / 128.0f + anchors[i].x_center;
            det.right_eye.y = b[5] / 128.0f + anchors[i].y_center;
            det.left_eye.x  = b[6] / 128.0f + anchors[i].x_center;
            det.left_eye.y  = b[7] / 128.0f + anchors[i].y_center;

            candidates.push_back(det);
        }

        if (candidates.empty()) return false;

        std::sort(candidates.begin(), candidates.end(),
                  [](const Detection& a, const Detection& b) { return a.score > b.score; });

        std::vector<bool> suppressed(candidates.size(), false);
        std::vector<Detection> kept;

        for (size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i]) continue;

            float w_sum = 0.0f;
            Detection avg{};
            for (size_t j = i; j < candidates.size(); ++j) {
                if (suppressed[j]) continue;
                if (compute_iou(candidates[i], candidates[j]) > 0.3f) {
                    suppressed[j] = true;
                    float w = candidates[j].score;
                    w_sum += w;
                    avg.xmin += candidates[j].xmin * w;
                    avg.ymin += candidates[j].ymin * w;
                    avg.xmax += candidates[j].xmax * w;
                    avg.ymax += candidates[j].ymax * w;
                    avg.right_eye.x += candidates[j].right_eye.x * w;
                    avg.right_eye.y += candidates[j].right_eye.y * w;
                    avg.left_eye.x  += candidates[j].left_eye.x * w;
                    avg.left_eye.y  += candidates[j].left_eye.y * w;
                }
            }
            avg.score = candidates[i].score;
            avg.xmin /= w_sum;
            avg.ymin /= w_sum;
            avg.xmax /= w_sum;
            avg.ymax /= w_sum;
            avg.right_eye.x /= w_sum;
            avg.right_eye.y /= w_sum;
            avg.left_eye.x  /= w_sum;
            avg.left_eye.y  /= w_sum;
            kept.push_back(avg);
        }

        const Detection& best = kept[0];
        auto unpad_x = [&](float nx) { return nx * max_dim - pad_x; };
        auto unpad_y = [&](float ny) { return ny * max_dim - pad_y; };

        float x1 = unpad_x(best.xmin);
        float y1 = unpad_y(best.ymin);
        float x2 = unpad_x(best.xmax);
        float y2 = unpad_y(best.ymax);

        float re_x = unpad_x(best.right_eye.x);
        float re_y = unpad_y(best.right_eye.y);
        float le_x = unpad_x(best.left_eye.x);
        float le_y = unpad_y(best.left_eye.y);

        out_roi.cx = 0.5f * (x1 + x2);
        out_roi.cy = 0.5f * (y1 + y2);
        out_roi.size = 1.5f * std::max(x2 - x1, y2 - y1);
        out_roi.rotation = std::atan2(le_y - re_y, le_x - re_x);

        return (out_roi.size > 10.0f);
    }

    bool extract_landmarks(const cv::Mat& bgr_frame, const RotatedRoi& roi,
                           FaceTrackingResult& out_res, RotatedRoi& next_roi) {
        const float half = roi.size * 0.5f;
        const float cos_r = std::cos(roi.rotation);
        const float sin_r = std::sin(roi.rotation);

        cv::Point2f src_pts[3] = {
            {roi.cx + (-half * cos_r - (-half) * sin_r), roi.cy + (-half * sin_r + (-half) * cos_r)},
            {roi.cx + ( half * cos_r - (-half) * sin_r), roi.cy + ( half * sin_r + (-half) * cos_r)},
            {roi.cx + (-half * cos_r - ( half) * sin_r), roi.cy + (-half * sin_r + ( half) * cos_r)}
        };
        cv::Point2f dst_pts[3] = {
            {0.0f, 0.0f},
            {256.0f, 0.0f},
            {0.0f, 256.0f}
        };

        cv::Mat warp_mat = cv::getAffineTransform(src_pts, dst_pts);
        cv::Mat inv_warp_mat;
        cv::invertAffineTransform(warp_mat, inv_warp_mat);

        cv::Mat aligned_bgr, aligned_rgb;
        cv::warpAffine(bgr_frame, aligned_bgr, warp_mat, cv::Size(256, 256),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        cv::cvtColor(aligned_bgr, aligned_rgb, cv::COLOR_BGR2RGB);

        float* input_ptr = landmarker.interpreter->typed_input_tensor<float>(0);
        const uint8_t* src_ptr = aligned_rgb.ptr<uint8_t>();
        const int total_elems = 256 * 256 * 3;
        constexpr float inv_255 = 1.0f / 255.0f;
        for (int i = 0; i < total_elems; ++i) {
            input_ptr[i] = static_cast<float>(src_ptr[i]) * inv_255;
        }

        if (landmarker.interpreter->Invoke() != kTfLiteOk) {
            return false;
        }

        const float* raw_landmarks = nullptr;
        float presence_logit = 10.0f;
        for (int out_idx : landmarker.interpreter->outputs()) {
            TfLiteTensor* t = landmarker.interpreter->tensor(out_idx);
            int flat_size = 1;
            for (int d = 0; d < t->dims->size; ++d) flat_size *= t->dims->data[d];

            if (flat_size == 1434) {
                raw_landmarks = landmarker.interpreter->typed_tensor<float>(out_idx);
            } else if (flat_size == 1) {
                presence_logit = landmarker.interpreter->typed_tensor<float>(out_idx)[0];
            }
        }
        if (!raw_landmarks) return false;

        float presence = sigmoid(presence_logit);
        if (presence < 0.50f) {
            return false;
        }

        const double m00 = inv_warp_mat.at<double>(0, 0);
        const double m01 = inv_warp_mat.at<double>(0, 1);
        const double m02 = inv_warp_mat.at<double>(0, 2);
        const double m10 = inv_warp_mat.at<double>(1, 0);
        const double m11 = inv_warp_mat.at<double>(1, 1);
        const double m12 = inv_warp_mat.at<double>(1, 2);

        out_res.landmarks.resize(478);
        float min_x = 1e9f, min_y = 1e9f;
        float max_x = -1e9f, max_y = -1e9f;

        for (int i = 0; i < 478; ++i) {
            float lx = raw_landmarks[i * 3 + 0];
            float ly = raw_landmarks[i * 3 + 1];

            float orig_x = static_cast<float>(m00 * lx + m01 * ly + m02);
            float orig_y = static_cast<float>(m10 * lx + m11 * ly + m12);

            out_res.landmarks[i] = {orig_x, orig_y};

            min_x = std::min(min_x, orig_x);
            min_y = std::min(min_y, orig_y);
            max_x = std::max(max_x, orig_x);
            max_y = std::max(max_y, orig_y);
        }

        int bx = static_cast<int>(std::round(min_x));
        int by = static_cast<int>(std::round(min_y));
        int bw = static_cast<int>(std::round(max_x - min_x));
        int bh = static_cast<int>(std::round(max_y - min_y));

        if (bw <= 5 || bh <= 5) return false;

        out_res.face_found = true;
        out_res.face_presence = presence;
        out_res.landmarks_bbox = cv::Rect(bx, by, bw, bh);

        cv::Point2f right_eye_outer = out_res.landmarks[33];
        cv::Point2f left_eye_outer  = out_res.landmarks[263];

        next_roi.cx = 0.5f * (min_x + max_x);
        next_roi.cy = 0.5f * (min_y + max_y);
        next_roi.size = 1.5f * std::max(max_x - min_x, max_y - min_y);
        next_roi.rotation = std::atan2(left_eye_outer.y - right_eye_outer.y,
                                       left_eye_outer.x - right_eye_outer.x);

        return true;
    }
};

FaceTracker::FaceTracker() : impl_(std::make_unique<Impl>()) {}
FaceTracker::~FaceTracker() = default;

bool FaceTracker::init(const std::string& detector_model_path,
                       const std::string& landmarks_model_path,
                       int num_threads) {
    return impl_->detector.init(detector_model_path, num_threads) &&
           impl_->landmarker.init(landmarks_model_path, num_threads);
}

void FaceTracker::reset() {
    impl_->has_tracked_roi = false;
}

FaceTrackingResult FaceTracker::track(const cv::Mat& bgr_frame) {
    FaceTrackingResult result;
    if (bgr_frame.empty()) return result;

    if (impl_->has_tracked_roi) {
        RotatedRoi next_roi{};
        if (impl_->extract_landmarks(bgr_frame, impl_->current_roi, result, next_roi)) {
            impl_->current_roi = next_roi;
            return result;
        }
        impl_->has_tracked_roi = false;
    }

    RotatedRoi detected_roi{};
    if (!impl_->detect_face(bgr_frame, detected_roi)) {
        return result;
    }

    RotatedRoi next_roi{};
    if (impl_->extract_landmarks(bgr_frame, detected_roi, result, next_roi)) {
        impl_->current_roi = next_roi;
        impl_->has_tracked_roi = true;
    }

    return result;
}
