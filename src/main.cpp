#include "pipeline.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

// Fixa o processo/thread principal nos Cores 1, 2 e 3 (ideal para RPi4 / BCM2711)
// Deixa o Core 0 livre para interrupções do SO e driver V4L2/USB da câmera
void set_realtime_cpu_affinity() {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    // Verifica quantos cores existem antes de setar (segurança para rodar no PC ou RPi4)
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
              << "Opcoes obrigatorias:\n"
              << "  --model <path>      Caminho para o modelo .tflite\n\n"
              << "Fonte de video (escolha uma, padrao: --cam 0):\n"
              << "  --cam <index>       Indice da camera V4L2 (ex: 0)\n"
              << "  --video <path>      Caminho para arquivo de video (.mp4, .avi)\n\n"
              << "Parametros geometricos do crop (ajustaveis conforme treino):\n"
              << "  --scale <float>     Fator de escala do quadrado (padrao: 2.2)\n"
              << "  --shift-y <float>   Deslocamento vertical relativo (padrao: 0.1)\n\n"
              << "Parametros de execucao e alerta:\n"
              << "  --threads <int>     Threads do delegate XNNPACK (padrao: 3)\n"
              << "  --window <int>      Tamanho da janela de suavizacao temporal (padrao: 5)\n"
              << "  --thresh <float>    Threshold de confianca para alerta (padrao: 0.75)\n"
              << "  --safe-idx <int>    Indice da classe 'direcao segura' (padrao: 0)\n";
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

    // Parse manual e direto dos argumentos de linha de comando
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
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
        } else {
            std::cerr << "Argumento desconhecido ou incompleto: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        std::cerr << "[Erro] O parametro --model e obrigatorio.\n";
        return 1;
    }

    // 1. Aplica isolamento de CPU antes de instanciar o pool de threads do XNNPACK
    set_realtime_cpu_affinity();

    // 2. Inicializa o pipeline e aloca tensores
    DriverMonitoringPipeline pipeline(cfg);
    std::cout << "[Pipeline] Carregando modelo: " << model_path 
              << " (scale=" << cfg.crop_cfg.scale 
              << ", shift_y=" << cfg.crop_cfg.shift_y 
              << ", threads=" << cfg.num_threads << ")\n";

    if (!pipeline.init(model_path)) {
        std::cerr << "[Erro] Falha critica ao inicializar o pipeline.\n";
        return 1;
    }

    // 3. Inicia o loop de captura e inferencia em tempo real
    std::cout << "[Pipeline] Iniciando execucao na fonte: " << source << "\n";
    pipeline.run_video_loop(source, is_camera);

    return 0;
}