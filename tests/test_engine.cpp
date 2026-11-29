#include "preprocessor.hpp"
#include "engine.hpp"
#include <chrono>
#include <iostream>
#include <numeric>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Uso: ./test_engine <caminho_modelo.tflite> <caminho_imagem.jpg>\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const std::string img_path = argv[2];

    // 1. Inicializa o motor TFLite + XNNPACK (3 threads)
    auto engine = create_tflite_engine();
    if (!engine->init(model_path, 3)) {
        std::cerr << "Falha ao inicializar o motor.\n";
        return 1;
    }
    std::cout << "Motor inicializado! Classes detectadas dinamicamente: " 
              << engine->get_num_classes() << "\n";

    // 2. Carrega imagem e gera crop
    cv::Mat frame = cv::imread(img_path);
    if (frame.empty()) {
        std::cerr << "Erro ao abrir imagem.\n";
        return 1;
    }
    cv::Rect mock_bbox(100, 100, 150, 150);
    cv::Mat crop_rgb = get_driver_crop(frame, mock_bbox);

    // 3. Warmup (descarta a 1ª execução para estabilizar cache e pool de threads)
    std::vector<float> probs;
    engine->run(crop_rgb, probs);

    // 4. Benchmark real (média de 100 inferências)
    const int iterations = 100;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (!engine->run(crop_rgb, probs)) {
            std::cerr << "Erro na inferencia.\n";
            return 1;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms = total_ms / iterations;

    // 5. Valida saída (Softmax deve somar ~1.0)
    float sum = std::accumulate(probs.begin(), probs.end(), 0.0f);
    std::cout << "Latencia media (cast + XNNPACK Invoke): " << avg_ms << " ms (" 
              << (1000.0 / avg_ms) << " FPS teorico)\n";
    std::cout << "Probabilidades (soma = " << sum << "): [ ";
    for (float p : probs) {
        std::cout << p << " ";
    }
    std::cout << "]\n";

    return 0;
}