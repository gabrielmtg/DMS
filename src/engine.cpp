#include "engine.hpp"
#include <cstring>
#include <iostream>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"

class TFLiteEngine : public InferenceEngine {
private:
    std::unique_ptr<tflite::FlatBufferModel> model_;
    std::unique_ptr<tflite::Interpreter> interpreter_;
    TfLiteDelegate* xnnpack_delegate_ = nullptr;
    int num_classes_ = 0;

public:
    ~TFLiteEngine() override {
        // O interpreter precisa ser destruído ANTES do delegate para evitar use-after-free
        interpreter_.reset();
        if (xnnpack_delegate_) {
            TfLiteXNNPackDelegateDelete(xnnpack_delegate_);
            xnnpack_delegate_ = nullptr;
        }
    }

    bool init(const std::string& model_path, int num_threads) override {
        // 1. Mapeia o FlatBuffer do modelo em memória
        model_ = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
        if (!model_) {
            std::cerr << "[Engine] Erro ao carregar modelo: " << model_path << "\n";
            return false;
        }

        // 2. Constrói o interpretador
        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder builder(*model_, resolver);
        builder(&interpreter_);
        if (!interpreter_) {
            std::cerr << "[Engine] Erro ao instanciar Interpreter.\n";
            return false;
        }

        // 3. Configura e injeta o delegate XNNPACK
        TfLiteXNNPackDelegateOptions xnn_opts = TfLiteXNNPackDelegateOptionsDefault();
        xnn_opts.num_threads = num_threads;
        xnnpack_delegate_ = TfLiteXNNPackDelegateCreate(&xnn_opts);

        if (interpreter_->ModifyGraphWithDelegate(xnnpack_delegate_) != kTfLiteOk) {
            std::cerr << "[Engine] Falha ao aplicar delegate XNNPACK.\n";
            return false;
        }

        // 4. Aloca os tensores na DRAM
        if (interpreter_->AllocateTensors() != kTfLiteOk) {
            std::cerr << "[Engine] Falha ao alocar tensores.\n";
            return false;
        }

        // 5. Lê dinamicamente a dimensão da saída [1, N_CLASSES]
        int output_idx = interpreter_->outputs()[0];
        TfLiteTensor* output_tensor = interpreter_->tensor(output_idx);
        if (output_tensor->dims->size < 2) {
            std::cerr << "[Engine] Shape de saida inesperado.\n";
            return false;
        }
        num_classes_ = output_tensor->dims->data[1];

        return true;
    }

    bool run(const cv::Mat& rgb_crop, std::vector<float>& out_probs) override {
        if (!interpreter_ || rgb_crop.empty() || !rgb_crop.isContinuous()) {
            return false;
        }

        // Ponteiro direto para a memória pré-alocada do tensor de entrada (1x160x160x3)
        float* input_ptr = interpreter_->typed_input_tensor<float>(0);
        const uint8_t* img_ptr = rgb_crop.ptr<uint8_t>();
        const int total_elements = rgb_crop.rows * rgb_crop.cols * rgb_crop.channels();

        // Cast uint8 -> float32 [0.0, 255.0] (sem divisão; normalização fica no grafo)
        for (int i = 0; i < total_elements; ++i) {
            input_ptr[i] = static_cast<float>(img_ptr[i]);
        }

        // Executa o forward pass no XNNPACK
        if (interpreter_->Invoke() != kTfLiteOk) {
            std::cerr << "[Engine] Erro durante Invoke().\n";
            return false;
        }

        // Copia as probabilidades do tensor de saída (Softmax já aplicado no grafo)
        const float* output_ptr = interpreter_->typed_output_tensor<float>(0);
        out_probs.resize(num_classes_);
        std::memcpy(out_probs.data(), output_ptr, num_classes_ * sizeof(float));

        return true;
    }

    int get_num_classes() const override {
        return num_classes_;
    }
};

std::unique_ptr<InferenceEngine> create_tflite_engine() {
    return std::make_unique<TFLiteEngine>();
}