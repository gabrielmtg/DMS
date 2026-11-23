#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;

    // Carrega o .tflite, injeta o XNNPACK e aloca os tensores
    virtual bool init(const std::string& model_path, int num_threads = 3) = 0;

    // Recebe o Mat RGB (160x160 uint8) do preprocessor, converte para float32 e roda a inferência
    virtual bool run(const cv::Mat& rgb_crop, std::vector<float>& out_probs) = 0;

    // Retorna quantas classes o modelo cuspiu (lido dinamicamente)
    virtual int get_num_classes() const = 0;
};

// Factory simples para instanciar o motor real sem expor detalhes do TFLite
std::unique_ptr<InferenceEngine> create_tflite_engine();