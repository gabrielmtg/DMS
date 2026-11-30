# Driver Monitoring System — Pipeline de Inferência em Tempo Real (`branch: pipeline`)

Implementação em C++17 do pipeline de visão computacional na borda (**Raspberry Pi 4 / SoC BCM2711 Cortex-A72**) para detecção de distração de motoristas. O sistema realiza a ingestão de vídeo, detecção e rastreamento facial em cascata (478 landmarks 3D), extração geométrica da região de interesse e classificação de baixa latência utilizando **TensorFlow Lite C++** acelerado pelo delegate **XNNPACK**, além de streaming visual via HTTP (MJPEG) para operação *headless*.

## Arquitetura e Responsabilidade dos Módulos

```text
.
├── CMakeLists.txt          # Build system (OpenCV modular, TFLite + XNNPACK, flags de otimização)
├── models/                 # Modelos .tflite (BlazeFace, FaceLandmarks v2, Classificador)
│   ├── face_detector.tflite
│   ├── face_landmarks_detector.tflite
│   ├── phone_classifier.tflite
│   └── dummy.tflite
├── include/                # Interfaces e contratos (.hpp)
│   ├── face_tracker.hpp    # Rastreamento facial em cascata (BlazeFace + 478 Landmarks)
│   ├── preprocessor.hpp    # Configuração (CropConfig) e assinatura do pré-processador
│   ├── engine.hpp          # Interface abstrata InferenceEngine (padrão PIMPL/Factory)
│   ├── mjpeg_server.hpp    # Servidor HTTP multipart/x-mixed-replace para preview headless
│   └── pipeline.hpp        # Estruturas de telemetria e orquestrador do loop em tempo real
├── src/                    # Implementações (.cpp)
│   ├── face_tracker.cpp    # Decodificação SSD/NMS, warp afim alinhado e reprojeção inversa
│   ├── preprocessor.cpp    # Recorte geométrico, zero-padding OOB, resize e conversão de cor
│   ├── engine.cpp          # Integração de baixo nível com TFLite C++ e delegate XNNPACK
│   ├── pipeline.cpp        # Captura V4L2/vídeo, tracking, suavização temporal (FIR) e HUD
│   └── main.cpp            # Entrypoint CLI e isolamento de afinidade de CPU (pthread)
└── tests/                  # Binários isolados de validação
    ├── test_crop.cpp       # Validação visual e de memória do recorte geométrico
    └── test_engine.cpp     # Benchmark de latência do forward pass e validação Softmax
```

### Detalhamento por Componente

1. **`face_tracker` (`face_tracker.hpp` / `face_tracker.cpp`)**
   * Implementa o rastreamento facial em dois estágios com aceleração XNNPACK:
     * **Estágio 1 — Detecção Global (`face_detector.tflite` / BlazeFace Short-Range):** Redimensiona o frame para `128x128` preservando *aspect ratio* (*letterbox*), normaliza em `[-1.0, 1.0]`, decodifica as 896 âncoras SSD e aplica *Weighted NMS* para obter a caixa facial e os pontos-chave dos olhos.
     * **Estágio 2 — Malha Facial (`face_landmarks_detector.tflite` / MediaPipe v2):** Aplica uma transformação afim (`cv::warpAffine`) expandida em `1.5x` e rotacionada pelo vetor interocular para alinhar o rosto em `256x256` (`[0.0, 1.0]`), extraindo os **478 landmarks** e reprojetando-os para coordenadas de pixel no frame original (`640x480`).
   * **Tracking Temporal entre Frames:** Após localizar o rosto, os frames subsequentes reutilizam a *bounding box* e o ângulo dos olhos dos 478 landmarks do frame anterior para alimentar diretamente o Estágio 2, pulando o BlazeFace até que o score de presença caia abaixo de `0.50`.

2. **`preprocessor` (`preprocessor.hpp` / `preprocessor.cpp`)**
   * Recebe o frame bruto (`BGR`) e a *bounding box* exata envolvente dos 478 landmarks em pixels, gerando o tensor de entrada `1x160x160x3` (`RGB`, `uint8` contíguo).
   * Expõe `scale` (padrão `2.2`) e `shift_y` (padrão `0.1`) via `CropConfig` para ajuste fino sem recompilação.

3. **`engine` (`engine.hpp` / `engine.cpp`)**
   * Encapsula a API do TensorFlow Lite e injeta o delegate **XNNPACK** antes de `AllocateTensors()` para vetorização SIMD (NEON no Cortex-A72 / AVX2 no x86).
   * Realiza o cast `uint8 -> float32` (`[0.0, 255.0]`) diretamente no ponteiro pré-alocado (`typed_input_tensor<float>(0)`), sem alocação dinâmica no loop crítico.
   * Lê dinamicamente o número de classes `N` a partir do shape de saída `[1, N]` do grafo.

4. **`pipeline` (`pipeline.hpp` / `pipeline.cpp`) & `mjpeg_server` (`mjpeg_server.hpp`)**
   * Orquestra captura (câmera física V4L2 ou arquivo de vídeo), rastreamento facial, recorte geométrico, classificação e telemetria granular (`capture_ms`, `tracking_ms`, `preprocess_ms`, `inference_ms`).
   * **Suavização Temporal (Pós-processamento):** Aplica um filtro de média móvel (FIR) sobre uma janela deslizante dos últimos $K$ frames (`history_window`, padrão `5`) antes de avaliar o *threshold* de alerta (`0.75`). Limpa o histórico automaticamente caso o rosto saia de cena.
   * **Preview MJPEG Headless:** Quando ativado com `--stream`, sobe um servidor TCP leve na porta `8080` que transmite o vídeo anotado (478 landmarks, caixa facial, quadrado expandido `2.2s` e HUD de latência/classe) diretamente para qualquer navegador na rede, eliminando dependência de servidor gráfico (X11/Wayland/Qt) no Raspberry Pi OS Lite.

5. **`main` (`main.cpp`)**
   * Faz o *parse* da CLI (`--model`, `--detector`, `--landmarks`, `--cam`, `--video`, `--scale`, `--shift-y`, `--threads`, `--window`, `--thresh`, `--safe-idx`, `--stream`).
   * **Isolamento de CPU (Linux/RPi4):** Invoca `pthread_setaffinity_np` para travar a thread principal e o pool de threads do XNNPACK nos **Cores 1, 2 e 3**, mantendo o **Core 0** livre para interrupções do kernel e I/O do barramento USB/V4L2 da câmera.

## Visão Computacional Clássica vs. Deep Learning no Pipeline

O sistema utiliza uma arquitetura de **Deep Learning em três estágios** (BlazeFace $\rightarrow$ FaceLandmarks v2 $\rightarrow$ Classificador), empregando visão clássica estritamente como processamento determinístico de sinal/imagem nas fronteiras entre modelos:

* **Onde há Visão Clássica (`face_tracker.cpp` / `preprocessor.cpp` / `pipeline.cpp`):**
  * **Transformações Afins e Geométricas:** Rotação e alinhamento da ROI interocular (`cv::getAffineTransform` / `cv::warpAffine`), *letterbox* e *zero-padding* fora de borda (`cv::copyMakeBorder` com `BORDER_CONSTANT` preto `(0,0,0)`).
  * **Reamostragem Espacial (`cv::INTER_AREA` / `cv::INTER_LINEAR`):** Redimensionamento para `128x128`, `256x256` e downsampling com média ponderada de área para `160x160` (prevenindo *aliasing*).
  * **Permutação de Espaço de Cor (`cv::cvtColor`):** Conversão linear `BGR` $\rightarrow$ `RGB`.
  * **Filtragem Estatística 1D:** Média móvel (FIR) sobre as probabilidades pós-Softmax.
* **Onde NÃO há Visão Clássica:**
  * Não são utilizados detectores clássicos (Haar Cascades, HOG+SVM), descritores manuais (SIFT, ORB, LBP) nem heurísticas geométricas explícitas (como cálculo de EAR/MAR sobre olhos e boca). Toda a detecção, extração de landmarks e classificação ocorre nas redes neurais `.tflite`.

## Como Compilar

### Dependências do Sistema
* Compilador C++17 (`g++` ou `clang++`)
* `CMake >= 3.16`
* `OpenCV` (módulos `core`, `imgproc`, `imgcodecs`, `videoio`)
* `Git` e acesso à internet na primeira compilação (para download automático do TensorFlow Lite + XNNPACK via `FetchContent`)

### Passos de Build (Modo Release)

> **Nota para CMake 4.0+ (Arch Linux / distros rolling):** Exporte `CMAKE_POLICY_VERSION_MINIMUM=3.5` e desative os testes/benchmarks internos do `FP16` e `XNNPACK`.

```bash
mkdir -p build && cd build

export CMAKE_POLICY_VERSION_MINIMUM=3.5

cmake -DCMAKE_BUILD_TYPE=Release \
      -DFP16_BUILD_TESTS=OFF \
      -DFP16_BUILD_BENCHMARKS=OFF \
      -DXNNPACK_BUILD_TESTS=OFF \
      -DXNNPACK_BUILD_BENCHMARKS=OFF \
      ..

cmake --build . -j$(nproc)
```

## Como Usar

### Referência Completa de Flags (`driver_monitor`)

| Flag | Padrão | Descrição |
| :--- | :--- | :--- |
| `--model <path>` | *(obrigatório)* | Caminho para o modelo classificador `.tflite` (ex: `models/phone_classifier.tflite`) |
| `--detector <path>` | `models/face_detector.tflite` | Modelo BlazeFace Short-Range (`128x128`) |
| `--landmarks <path>` | `models/face_landmarks_detector.tflite` | Modelo MediaPipe Face Landmarker v2 (`256x256`) |
| `--cam <index>` | `0` | Índice da câmera V4L2 (`/dev/video<index>`) |
| `--video <path>` | — | Caminho para arquivo de vídeo gravado (`.mp4`, `.avi`) |
| `--scale <float>` | `2.2` | Fator de expansão do lado do quadrado em relação à caixa facial |
| `--shift-y <float>` | `0.1` | Deslocamento vertical relativo ao lado da caixa facial |
| `--threads <int>` | `3` | Número de threads do delegate XNNPACK |
| `--window <int>` | `5` | Tamanho da janela deslizante do filtro temporal |
| `--thresh <float>` | `0.75` | Limiar de confiança média para disparo de `[ALERTA]` |
| `--safe-idx <int>` | `0` | Índice da classe correspondente à direção segura |
| `--stream` | `false` | Ativa o servidor HTTP MJPEG de preview na porta `8080` |

### Exemplos de Execução

```bash
# 1. Pipeline completo em tempo real com câmera USB/CSI (V4L2)
./build/driver_monitor --model models/phone_classifier.tflite --cam 0

# 2. Pipeline completo sobre arquivo de vídeo gravado
./build/driver_monitor --model models/phone_classifier.tflite --video teste.mp4

# 3. Rodando em modo headless no Raspberry Pi com preview MJPEG via rede
./build/driver_monitor --model models/phone_classifier.tflite --cam 0 --stream

# 4. Ajustando hiperparâmetros de crop e limiar de alerta
./build/driver_monitor --model models/phone_classifier.tflite --video teste.mp4 \
    --scale 2.2 --shift-y 0.1 --window 5 --thresh 0.75 --safe-idx 0 --stream
```

### Visualizando o Vídeo / Câmera Remotamente (Servidor MJPEG)

Como o Raspberry Pi opera sem ambiente gráfico (*headless*), a flag `--stream` inicia um servidor HTTP embutido na porta **`8080`** com visualização em tempo real dos **478 landmarks**, da *bounding box* facial, do quadrado expandido (`2.2s`) e da telemetria de inferência.

1. Inicie o binário no Raspberry Pi com `--stream` (funciona tanto com `--cam 0` quanto com `--video <arquivo>`).
2. Descubra o IP da placa na rede local (`hostname -I`).
3. Abra no navegador do seu computador ou celular (ou via `mpv` / `vlc`):
   ```text
   http://<IP_DO_RASPBERRY>:8080
   ```
   *(Caso esteja conectado via túnel SSH sem acesso direto à sub-rede da placa, redirecione a porta com `ssh -L 8080:localhost:8080 <usuario>@<IP_DO_RASPBERRY>` e acesse `http://localhost:8080`).*

### Binários de Teste Isolado

```bash
# Validação isolada do recorte geométrico (gera resultado_crop.jpg)
./build/test_crop caminho/para/imagem.jpg

# Benchmark de latência do motor TFLite + XNNPACK (100 iterações)
./build/test_engine models/phone_classifier.tflite caminho/para/imagem.jpg
```

## Contrato de Integração com ML (DMD)

Para plugar novas versões do modelo treinado sem alterar o código C++, o arquivo `.tflite` passado em `--model` deve respeitar:

1. **Input Tensor:** Shape `[1, 160, 160, 3]`, tipo `float32`, layout `NHWC`, canais `RGB`, valores na faixa `[0.0, 255.0]` (**normalização embutida como primeira camada do grafo**).
2. **Output Tensor:** Shape `[1, N]`, tipo `float32`, com **`Softmax` embutido como último nó do grafo**. O C++ detecta `N` dinamicamente na inicialização; informe via `--safe-idx <int>` o índice da classe segura.