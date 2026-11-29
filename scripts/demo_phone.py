"""Teste ao vivo do classificador de celular: webcam ou vídeo -> FaceLandmarker -> crop -> .tflite.

Serve para conferir o modelo no notebook antes de ele ir para o runtime da Pi. Mostra o
quadro com a caixa do crop, o crop que o modelo recebe e as probabilidades: as do quadro
atual e a média dos últimos quadros. O crop e a normalização vêm do JSON do modelo, como
no runtime.

Teclas: q ou Esc sai; s salva o quadro, o crop e as probabilidades em --snapshots.
"""

import argparse
import json
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from ai_edge_litert.interpreter import Interpreter

from dms.capture import open_source, preprocess
from dms.crop import crop_box, phone_crop
from dms.perception import Landmarker

WINDOW = "DMS - classificador de celular"
PANEL = 280
CROP_VIEW = 240
NO_FACE = "sem rosto"
# BGR
COLORS = {
    "normal": (80, 190, 80),
    "phone_call": (60, 60, 230),
    "drinking": (0, 160, 255),
    "hair_makeup": (210, 150, 40),
}


class PhoneClassifier:
    """O .tflite com o contrato do JSON ao lado: crop RGB size x size, float32 de 0 a 255."""

    def __init__(self, model_path: Path, threads: int | None = None):
        meta = json.loads(model_path.with_suffix(".json").read_text())
        self.classes: list[str] = meta["classes"]
        self.scale = meta["crop"]["scale"]
        self.shift = meta["crop"]["shift"]
        self.size = meta["crop"]["size"]
        self._interpreter = Interpreter(model_path=str(model_path), num_threads=threads)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]["index"]
        self._output = self._interpreter.get_output_details()[0]["index"]

    def crop(self, rgb: np.ndarray, landmarks: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
        height, width = rgb.shape[:2]
        box = crop_box(landmarks, width, height, self.scale, self.shift)
        return phone_crop(rgb, landmarks, self.scale, self.shift, self.size), box

    def __call__(self, crop_rgb: np.ndarray) -> np.ndarray:
        self._interpreter.set_tensor(self._input, crop_rgb[None].astype(np.float32))
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._output)[0].copy()


def _bar(canvas, x, y, name, value, color, highlight):
    cv2.putText(canvas, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    top = y + 6
    cv2.rectangle(canvas, (x, top), (x + CROP_VIEW, top + 14), (60, 60, 60), -1)
    cv2.rectangle(canvas, (x, top), (x + round(CROP_VIEW * value), top + 14), color, -1)
    if highlight:
        cv2.rectangle(canvas, (x - 2, top - 2), (x + CROP_VIEW + 2, top + 16), (255, 255, 255), 1)
    cv2.putText(canvas, f"{value:.2f}", (x + CROP_VIEW - 38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)


def draw(
    rgb: np.ndarray,
    classes: list[str],
    box: tuple[int, int, int] | None,
    crop_rgb: np.ndarray | None,
    probs: np.ndarray | None,
    smoothed: np.ndarray | None,
    window: int,
    status: str,
) -> np.ndarray:
    """Quadro com a caixa do crop à esquerda; crop, barras e números à direita."""
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = frame.shape[:2]
    canvas = np.full((max(height, 560), width + PANEL, 3), 30, np.uint8)
    label = classes[int(smoothed.argmax())] if smoothed is not None else None
    if box is not None:
        left, top, side = box
        color = COLORS.get(label, (255, 255, 255))
        cv2.rectangle(frame, (left, top), (left + side, top + side), color, 2)
        cv2.putText(frame, label or "", (max(left, 0) + 4, max(top, 0) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    canvas[:height, :width] = frame

    x = width + 20
    if crop_rgb is not None:
        view = cv2.resize(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), (CROP_VIEW, CROP_VIEW), interpolation=cv2.INTER_NEAREST)
        canvas[20 : 20 + CROP_VIEW, x : x + CROP_VIEW] = view
    else:
        cv2.rectangle(canvas, (x, 20), (x + CROP_VIEW, 20 + CROP_VIEW), (60, 60, 60), -1)
        cv2.putText(canvas, NO_FACE, (x + 70, 20 + CROP_VIEW // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    y = 20 + CROP_VIEW + 30
    cv2.putText(canvas, f"media de {window} quadros", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    y += 28
    for i, name in enumerate(classes):
        value = float(smoothed[i]) if smoothed is not None else 0.0
        _bar(canvas, x, y, name, value, COLORS.get(name, (200, 200, 200)), name == label)
        y += 44
    now = f"{classes[int(probs.argmax())]} {probs.max():.2f}" if probs is not None else NO_FACE
    cv2.putText(canvas, f"quadro atual: {now}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, status, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    return canvas


def window_closed() -> bool:
    """No backend Qt, fechar a última janela no X destrói a GUI inteira, e consultar a
    janela depois disso dá erro em vez de devolver 0. As duas coisas valem como fechada."""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def save_snapshot(folder: Path, view, crop_rgb, classes, probs, smoothed) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    label = classes[int(smoothed.argmax())] if smoothed is not None else "sem_rosto"
    stem = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}_{label}"
    cv2.imwrite(f"{stem}_tela.png", view)
    info = {"classes": classes}
    if crop_rgb is not None:
        cv2.imwrite(f"{stem}_crop.png", cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
        info["quadro"] = np.round(probs, 4).tolist()
        info["media"] = np.round(smoothed, 4).tolist()
    Path(f"{stem}.json").write_text(json.dumps(info, indent=2))
    return stem


def summary(classes, counts: Counter, frames: int, face_ms: list, model_ms: list, wall: float) -> str:
    lines = [f"\n{frames} quadros em {wall:.1f} s ({frames / max(wall, 1e-9):.1f} FPS)"]
    if not frames:
        return lines[0]
    lines.append(f"sem rosto: {counts[NO_FACE] / frames:.0%}")
    with_face = frames - counts[NO_FACE]
    if with_face:
        lines.append("classe prevista por quadro (com rosto):")
        lines += [f"  {name:<12} {counts[name] / with_face:6.1%}" for name in classes]
        lines.append(f"latência média: FaceLandmarker {np.mean(face_ms):.1f} ms, modelo {np.mean(model_ms):.1f} ms")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="índice da câmera ou caminho de vídeo")
    parser.add_argument("--model", default="models/phone_classifier.tflite", type=Path)
    parser.add_argument("--config", default="configs/default.yaml", help="captura e FaceLandmarker")
    parser.add_argument("--smooth", type=int, default=10, help="quadros na média das probabilidades")
    parser.add_argument("--duration", type=float, default=0, help="para sozinho depois de N segundos (0 = só com q)")
    parser.add_argument("--threads", type=int, help="threads do LiteRT (padrão: o do LiteRT)")
    parser.add_argument("--snapshots", default="runs/demo", type=Path, help="onde a tecla s salva")
    parser.add_argument("--loop", action="store_true", help="repete o vídeo")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    classifier = PhoneClassifier(args.model, args.threads)
    landmarker = Landmarker(cfg["perception"])
    source = open_source(args.source, cfg["capture"], loop=args.loop)
    history: deque[np.ndarray] = deque(maxlen=args.smooth)
    counts: Counter = Counter()
    face_ms: list[float] = []
    model_ms: list[float] = []
    frames = 0
    fps = 0.0
    first_ts = None
    start = last = time.perf_counter()
    # GUI_NORMAL tira a barra de ferramentas e a de status que o backend Qt põe na janela.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    print(f"modelo {args.model} ({', '.join(classifier.classes)}); q ou Esc sai, s salva em {args.snapshots}")
    try:
        while not args.duration or time.perf_counter() - start < args.duration:
            frame = source.read()
            if frame is None:
                break
            first_ts = frame.timestamp_ms if first_ts is None else first_ts
            rgb = preprocess(frame.bgr, cfg["capture"])
            t0 = time.perf_counter()
            landmarks = Landmarker.to_array(landmarker.infer(rgb, frame.timestamp_ms))
            t1 = time.perf_counter()
            crop_rgb = box = probs = None
            if landmarks is not None:
                crop_rgb, box = classifier.crop(rgb, landmarks)
                probs = classifier(crop_rgb)
                history.append(probs)
                face_ms.append((t1 - t0) * 1000)
                model_ms.append((time.perf_counter() - t1) * 1000)
                counts[classifier.classes[int(probs.argmax())]] += 1
            else:
                counts[NO_FACE] += 1
            frames += 1
            smoothed = np.mean(history, axis=0) if history else None

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if frames > 1 else 0.0
            last = now
            status = f"{fps:.0f} FPS | rosto {(t1 - t0) * 1000:.0f} ms"
            if model_ms and probs is not None:
                status += f" | modelo {model_ms[-1]:.1f} ms"
            view = draw(rgb, classifier.classes, box, crop_rgb, probs, smoothed, args.smooth, status)
            cv2.imshow(WINDOW, view)

            # Em vídeo, segura o quadro até a hora certa; na câmera a espera sai negativa.
            behind = (frame.timestamp_ms - first_ts) / 1000 - (time.perf_counter() - start)
            key = cv2.waitKey(max(1, int(behind * 1000))) & 0xFF
            if key in (ord("q"), 27) or window_closed():
                break
            if key == ord("s"):
                stem = save_snapshot(args.snapshots, view, crop_rgb, classifier.classes, probs, smoothed)
                print(f"salvo: {stem}_*")
    finally:
        source.close()
        landmarker.close()
        cv2.destroyAllWindows()
    print(summary(classifier.classes, counts, frames, face_ms, model_ms, time.perf_counter() - start))


if __name__ == "__main__":
    main()
