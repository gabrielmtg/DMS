#include "pipeline.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

void set_realtime_cpu_affinity() {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    long num_cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (num_cores >= 4) {
        CPU_SET(1, &cpuset);
        CPU_SET(2, &cpuset);
        CPU_SET(3, &cpuset);

        pthread_t current_thread = pthread_self();
        if (pthread_setaffinity_np(current_thread, sizeof(cpu_set_t), &cpuset) != 0) {
            std::cerr << "[Aviso] Falha ao configurar afinidade de CPU.\n";
        } else {
            std::cout << "[Sistema] Afinidade de CPU travada nos Cores 1, 2 e 3 (Core 0 isolado).\n";
        }
    }
#endif
}

void print_usage(const char* prog_name) {
    std::cout << "Uso: " << prog_name << " --model <caminho.tflite> [opcoes]\n\n"
              << "  --model <path>      Caminho para o classificador .tflite (ex: models/phone_classifier.tflite)\n"
              << "  --detector <path>   Caminho para o face_detector.tflite (padrao: models/face_detector.tflite)\n"
              << "  --landmarks <path>  Caminho para o face_landmarks_detector.tflite (padrao: models/face_landmarks_detector.tflite)\n"
              << "  --cam <index>       Indice da camera V4L2 (ex: 0)\n"
              << "  --video <path>      Caminho para arquivo de video (.mp4, .avi)\n"
              << "  --scale <float>     Fator de escala do quadrado (padrao: 2.2)\n"
              << "  --shift-y <float>   Deslocamento vertical relativo (padrao: 0.1)\n"
              << "  --threads <int>     Threads do delegate XNNPACK (padrao: 3)\n"
              << "  --window <int>      Tamanho da janela temporal (padrao: 5)\n"
              << "  --thresh <float>    Threshold de confianca para alerta (padrao: 0.75)\n"
              << "  --safe-idx <int>    Indice da classe 'direcao segura' (padrao: 0)\n"
              << "  --stream            Ativa preview MJPEG via HTTP na porta 8080\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string model_path;
    std::string source = "0";
    bool is_camera = true;
    PipelineConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--detector" && i + 1 < argc) {
            cfg.detector_model_path = argv[++i];
        } else if (arg == "--landmarks" && i + 1 < argc) {
            cfg.landmarks_model_path = argv[++i];
        } else if (arg == "--cam" && i + 1 < argc) {
            source = argv[++i];
            is_camera = true;
        } else if (arg == "--video" && i + 1 < argc) {
            source = argv[++i];
            is_camera = false;
        } else if (arg == "--scale" && i + 1 < argc) {
            cfg.crop_cfg.scale = std::stof(argv[++i]);
        } else if (arg == "--shift-y" && i + 1 < argc) {
            cfg.crop_cfg.shift_y = std::stof(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.num_threads = std::stoi(argv[++i]);
        } else if (arg == "--window" && i + 1 < argc) {
            cfg.history_window = std::stoi(argv[++i]);
        } else if (arg == "--thresh" && i + 1 < argc) {
            cfg.alert_threshold = std::stof(argv[++i]);
        } else if (arg == "--safe-idx" && i + 1 < argc) {
            cfg.safe_class_index = std::stoi(argv[++i]);
        } else if (arg == "--stream") {
            cfg.enable_stream = true;
        } else {
            std::cerr << "Argumento desconhecido: " << arg << "\n";
            return 1;
        }
    }

    if (model_path.empty()) {
        std::cerr << "[Erro] O parametro --model e obrigatorio.\n";
        return 1;
    }

    set_realtime_cpu_affinity();

    DriverMonitoringPipeline pipeline(cfg);
    if (!pipeline.init(model_path)) {
        std::cerr << "[Erro] Falha ao inicializar o pipeline.\n";
        return 1;
    }

    pipeline.run_video_loop(source, is_camera);
    return 0;
}
