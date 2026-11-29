# Driver Monitoring System — Pipeline de Inferência em Tempo Real (`branch: pipeline`)

Implementação em C++ do pipeline de visão computacional na borda (**Raspberry Pi 4 / SoC BCM2711 Cortex-A72**) para detecção de distração de motoristas. O sistema realiza a ingestão de vídeo, extração geométrica da região de interesse facial e inferência de baixa latência utilizando **TensorFlow Lite C++** acelerado pelo delegate **XNNPACK**.

## Arquitetura e Responsabilidade dos Módulos

```text
.
├── CMakeLists.txt          # Build system (OpenCV modular, TFLite + XNNPACK, flags de otimização)
├── models/                 # Modelos .tflite exportados (dummy e produção)
├── include/                # Interfaces e contratos (.hpp)
│   ├── preprocessor.hpp    # Configuração (CropConfig) e assinatura do pré-processador
│   ├── engine.hpp          # Interface abstrata InferenceEngine (padrão PIMPL/Factory)
│   └── pipeline.hpp        # Estruturas de telemetria e orquestrador do loop em tempo real
├── src/                    # Implementações (.cpp)
│   ├── preprocessor.cpp    # Recorte geométrico, zero-padding OOB, resize e conversão de cor
│   ├── engine.cpp          # Integração de baixo nível com TFLite C++ e delegate XNNPACK
│   ├── pipeline.cpp        # Captura V4L2/vídeo, suavização temporal (FIR) e profiling
│   └── main.cpp            # Entrypoint CLI e isolamento de afinidade de CPU (pthread)
└── tests/                  # Binários isolados de validação
    ├── test_crop.cpp       # Validação visual e de memória do recorte geométrico
    └── test_engine.cpp     # Benchmark de latência do forward pass e validação Softmax
```

### Detalhamento por Componente

1. **`preprocessor` (`preprocessor.hpp` / `preprocessor.cpp`)**
   * Converte o frame bruto da câmera (`640x480`, `BGR`) e o *bounding box* facial (478 landmarks do MediaPipe) no tensor de entrada `1x160x160x3` (`RGB`, `uint8` contíguo).
   * Expõe `scale` (padrão `2.2`) e `shift_y` (padrão `0.1`) via `CropConfig` para ajuste fino sem alteração de lógica.

2. **`engine` (`engine.hpp` / `engine.cpp`)**
   * Encapsula toda a API do TensorFlow Lite, evitando vazamento de headers pesados para o restante do projeto.
   * Instancia e injeta o delegate **XNNPACK** antes de `AllocateTensors()` para vetorização SIMD em CPU ARM/x86.
   * Realiza o cast direto `uint8 -> float32` (`[0.0, 255.0]`) diretamente no ponteiro pré-alocado do tensor de entrada (`typed_input_tensor<float>(0)`), sem alocação dinâmica no loop crítico.
   * Lê dinamicamente o número de classes `N` a partir do shape de saída `[1, N]` do grafo.

3. **`pipeline` (`pipeline.hpp` / `pipeline.cpp`)**
   * Orquestra a captura contínua (câmera física V4L2 ou arquivo `.mp4`/`.avi`), o pré-processamento e a inferência.
   * **Suavização Temporal (Pós-processamento):** Aplica um filtro de média móvel (FIR) sobre uma janela deslizante dos últimos $K$ frames (`history_window`, padrão `5`) antes de executar o `argmax` e avaliar o *threshold* de alerta (`0.75`), evitando falsos positivos por oscilação de um único quadro.
   * **Telemetria Granular:** Mede individualmente com `std::chrono::high_resolution_clock` as latências de captura (`capture_ms`), pré-processamento (`preprocess_ms`) e inferência (`inference_ms`).

4. **`main` (`main.cpp`)**
   * Faz o *parse* dos argumentos de linha de comando (`--model`, `--cam`, `--video`, `--scale`, `--shift-y`, `--threads`, `--window`, `--thresh`, `--safe-idx`).
   * **Isolamento de CPU (RPi4):** Invoca `pthread_setaffinity_np` antes da inicialização do interpretador para travar a thread principal e o pool de threads do XNNPACK nos **Cores 1, 2 e 3**, deixando o **Core 0** livre para interrupções do kernel Linux e I/O do driver USB/V4L2 da câmera.

## Visão Computacional Clássica vs. Deep Learning no Pipeline

O sistema utiliza uma arquitetura de **Deep Learning em dois estágios** (detecção de landmarks + classificação de estado), empregando métodos clássicos estritamente como processamento determinístico de sinal/imagem na etapa de preparação:

* **Onde há Visão Clássica (`preprocessor.cpp`):**
  * **Transformação Geométrica e Zero-Padding:** Cálculo de intersecção segura (`safe_roi`) e preenchimento de bordas constantes (`cv::copyMakeBorder` com `BORDER_CONSTANT` preto `(0,0,0)`) quando o quadrado expandido ultrapassa os limites físicos do frame, evitando *segmentation faults* e mantendo a escala espacial intacta.
  * **Filtragem Espacial / Reamostragem (`cv::INTER_AREA`):** Downsampling para `160x160` utilizando média ponderada de área de pixels, prevenindo *aliasing* (efeito *moiré*) na redução de escala.
  * **Permutação de Espaço de Cor (`cv::cvtColor`):** Conversão linear de canais `BGR` (padrão OpenCV/V4L2) para `RGB` (padrão de treino).
  * **Filtragem Estatística 1D (`pipeline.cpp`):** Média móvel sobre o vetor de probabilidades do Softmax.
* **Onde NÃO há Visão Clássica:**
  * Não são utilizados detectores clássicos (Haar Cascades, HOG+SVM), descritores manuais (SIFT, ORB, LBP) nem heurísticas geométricas explícitas (como cálculo de EAR/MAR sobre olhos e boca). Toda a extração de características e classificação ocorre nas camadas convolucionais do modelo `.tflite`.

## Como Compilar

### Dependências do Sistema
* Compilador C++17 (`g++` ou `clang++`)
* `CMake >= 3.16`
* `OpenCV` (apenas os módulos `core`, `imgproc`, `imgcodecs`, `videoio`)
* `Git` e conexão com a internet na primeira compilação (para download automático do TensorFlow Lite + XNNPACK via `FetchContent`)

### Passos de Build (Modo Release)

> **Nota para CMake 4.0+ (Arch Linux / distros rolling):** É obrigatório exportar `CMAKE_POLICY_VERSION_MINIMUM=3.5` e desativar os testes/benchmarks internos do `FP16` e `XNNPACK` para compatibilidade com as sub-dependências do TensorFlow Lite.

```bash
mkdir -p build && cd build

export CMAKE_POLICY_VERSION_MINIMUM=3.5

cmake -DCMAKE_BUILD_TYPE=Release \
      -DFP16_BUILD_TESTS=OFF \
      -DFP16_BUILD_BENCHMARKS=OFF \
      -DXNNPACK_BUILD_TESTS=OFF \
      -DXNNPACK_BUILD_BENCHMARKS=OFF \
      ..

make -j$(nproc)
```

*(Para cross-compilação ou build nativo no Raspberry Pi 4, substitua `-march=native` por `-mcpu=cortex-a72 -mfpu=neon-fp-armv8` no `CMakeLists.txt`).*

### Executando os Binários

```bash
# 1. Teste isolado do recorte geométrico (gera resultado_crop.jpg)
./test_crop ../caminho/para/imagem.jpg

# 2. Benchmark de latência do motor TFLite + XNNPACK (100 iterações)
./test_engine ../models/dummy.tflite ../caminho/para/imagem.jpg

# 3. Pipeline completo em tempo real (Webcam V4L2)
./driver_monitor --model ../models/dummy.tflite --cam 0

# 4. Pipeline completo em arquivo de vídeo com hiperparâmetros customizados
./driver_monitor --model ../models/dummy.tflite --video ../teste.mp4 --scale 2.2 --shift-y 0.1
```

## Como Linkar com a Parte de ML (Gabriel)

A integração entre o pipeline C++ e o modelo treinado no DMD ocorre sem necessidade de alterar o código-fonte, desde que os contratos abaixo sejam respeitados:

### 1. Plugando o Modelo `.tflite` Treinado
Salve o modelo exportado em `models/dmd_classifier.tflite` e passe o caminho via flag `--model`. O modelo **deve** obedecer ao contrato:
* **Input Tensor:** Shape `[1, 160, 160, 3]`, tipo `float32`, layout `NHWC`, canais `RGB`, faixa de valores `[0.0, 255.0]` (**normalização embutida como primeira camada do grafo**).
* **Output Tensor:** Shape `[1, N]`, tipo `float32`, com a operação de **`Softmax` embutida como último nó do grafo**. O C++ lê `N` dinamicamente na inicialização; basta informar via `--safe-idx <int>` qual índice corresponde à classe de direção segura.

### 2. Calibrando os Hiperparâmetros do Crop
Caso o Gabriel ajuste o fator de expansão ou o deslocamento vertical durante a inspeção dos vídeos de celular do DMD, basta passar os novos valores na execução:

```bash
./driver_monitor --model ../models/dmd_classifier.tflite --scale <NOVO_SCALE> --shift-y <NOVO_SHIFT> --safe-idx <INDICE_SAFE>
```

### 3. Validação Cruzada (Python vs. C++)
Para garantir paridade numérica exata entre o dataset de treino e a inferência na borda:
1. Coloque o script de referência Python do Gabriel e uma imagem de teste na pasta `scripts/`.
2. Execute o `./test_crop` sobre a mesma imagem e bounding box.
3. Compare a matriz RGB `160x160x3` gerada pelo C++ com o array NumPy gerado pelo script Python (devem apresentar diferença máxima $\le 1$ bit de arredondamento por canal devido ao `std::round` / `INTER_AREA`).