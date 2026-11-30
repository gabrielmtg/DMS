"""Vídeo de teste do classificador de celular, montado com os crops do dataset.

Serve para testar o runtime sem câmera. Cada crop 160x160 é ampliado e centrado num
quadro preto do tamanho da captura (640x480 no default.yaml); o runtime acha o rosto de
novo e refaz um crop parecido com o original. Os crops entram em ordem de motorista,
clipe e quadro, e cada um fica --hold quadros na tela.

Saídas, com o mesmo nome e extensões diferentes:
- .mp4: H.264, sem nada desenhado no quadro.
- .csv: uma linha por quadro, com o rótulo e a saída de referência, que é o pipeline em
  Python lendo o próprio .mp4 (FaceLandmarker -> crop -> .tflite).
- .json: resumo da referência e o sha256 do modelo usado.

Use a validação: o teste é para a avaliação final.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from demo_phone import PhoneClassifier
from dms.capture import VideoSource, preprocess
from dms.perception import Landmarker
from dms_train.phone_data import (
    confusion_matrix,
    format_report,
    macro_f1,
    per_class_scores,
    read_index,
    rows_for_split,
)


def find_ffmpeg(path: str | None) -> str:
    if path:
        return path
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg não encontrado: instale (sudo apt install ffmpeg) ou passe --ffmpeg")


def frame_for(crop_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Crop ampliado para o maior quadrado que cabe, centrado num quadro preto."""
    side = min(width, height)
    frame = np.zeros((height, width, 3), np.uint8)
    x, y = (width - side) // 2, (height - side) // 2
    frame[y : y + side, x : x + side] = cv2.resize(crop_bgr, (side, side), interpolation=cv2.INTER_LINEAR)
    return frame


def encode(rows, data: Path, out: Path, width: int, height: int, fps: int, hold: int, crf: int, ffmpeg: str) -> None:
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for row in rows:
        frame = frame_for(cv2.imread(str(data / row["crop"])), width, height).tobytes()
        for _ in range(hold):
            proc.stdin.write(frame)
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f"ffmpeg falhou (código {proc.returncode})")


def scores(y_true, y_pred, names) -> tuple[np.ndarray, dict]:
    cm = confusion_matrix(y_true, y_pred, len(names))
    f1 = per_class_scores(cm)["f1"]
    return cm, {
        "macro_f1": round(macro_f1(cm), 4),
        "accuracy": round(float(np.trace(cm) / max(cm.sum(), 1)), 4),
        "per_class_f1": {name: round(float(f1[i]), 4) for i, name in enumerate(names)},
        "confusion": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="pasta dos crops, com o índice e o splits.json")
    parser.add_argument("--index", default="index_clean.csv")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--out", type=Path, help="padrão: runs/phone_test_video/phone_test_<split>.mp4")
    parser.add_argument("--model", default="models/phone_classifier.tflite", type=Path)
    parser.add_argument("--config", default="configs/default.yaml", type=Path, help="resolução da captura e FaceLandmarker")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--hold", type=int, default=3, help="quadros de vídeo por crop")
    parser.add_argument("--crf", type=int, default=16, help="qualidade do H.264; menor é melhor")
    parser.add_argument("--ffmpeg", help="padrão: o do PATH ou o do imageio-ffmpeg")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    width, height = cfg["capture"]["width"], cfg["capture"]["height"]
    out = args.out or Path(f"runs/phone_test_video/phone_test_{args.split}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        print("Atenção: o teste é para a avaliação final; ajustar algo depois de olhar invalida o resultado.\n")

    splits = json.loads((args.data / "splits.json").read_text())
    rows = rows_for_split(read_index(args.data, args.index), splits, args.split)
    if not rows:
        raise SystemExit(f"nenhum crop no split {args.split}")
    # S2 antes de S14; dentro do motorista, clipe por clipe, em ordem de quadro.
    rows.sort(key=lambda r: (len(r["subject"]), r["subject"], r["video"], int(r["frame"])))

    encode(rows, args.data, out, width, height, args.fps, args.hold, args.crf, find_ffmpeg(args.ffmpeg))
    print(f"vídeo: {out} ({len(rows)} crops x {args.hold} = {len(rows) * args.hold} quadros a {args.fps} FPS)")

    classifier = PhoneClassifier(args.model)
    names = classifier.classes
    landmarker = Landmarker(cfg["perception"])
    source = VideoSource(str(out))
    columns = ["frame", "timestamp_ms", "subject", "label", "class", "crop", "face", "left", "top", "side"]
    columns += [f"p_{name}" for name in names] + ["pred"]
    y_true, y_pred, no_face, index = [], [], 0, 0
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        while (frame := source.read()) is not None:
            row = rows[index // args.hold]
            rgb = preprocess(frame.bgr, cfg["capture"])
            landmarks = Landmarker.to_array(landmarker.infer(rgb, frame.timestamp_ms))
            line = [index, frame.timestamp_ms, row["subject"], row["label"], row["class"], row["crop"]]
            if landmarks is None:
                no_face += 1
                line += [0, "", "", ""] + [""] * len(names) + [""]
            else:
                crop_rgb, box = classifier.crop(rgb, landmarks)
                probs = classifier(crop_rgb)
                pred = int(probs.argmax())
                y_true.append(names.index(row["class"]))
                y_pred.append(pred)
                line += [1, *box] + [f"{p:.6f}" for p in probs] + [names[pred]]
            writer.writerow(line)
            index += 1
    source.close()
    landmarker.close()
    if index != len(rows) * args.hold:
        raise SystemExit(f"o vídeo tem {index} quadros, esperava {len(rows) * args.hold}")

    # O mesmo modelo direto nos crops do dataset, sem passar pelo vídeo: mostra quanto
    # a ida e volta (ampliar, H.264, achar o rosto de novo, recortar) muda o resultado.
    direct = [
        int(classifier(cv2.cvtColor(cv2.imread(str(args.data / row["crop"])), cv2.COLOR_BGR2RGB)).argmax())
        for row in rows
    ]
    cm_video, video_scores = scores(y_true, y_pred, names)
    _, direct_scores = scores([names.index(r["class"]) for r in rows], direct, names)

    summary = {
        "video": out.name,
        "width": width,
        "height": height,
        "fps": args.fps,
        "hold": args.hold,
        "frames": index,
        "crops": len(rows),
        "split": args.split,
        "index": args.index,
        "subjects": sorted({r["subject"] for r in rows}, key=lambda s: (len(s), s)),
        "class_counts": {name: sum(r["class"] == name for r in rows) for name in names},
        "model": str(args.model),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "reference": {"no_face": round(no_face / index, 4), **video_scores},
        "direct_on_crops": direct_scores,
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\nreferência pelo vídeo (quadros com rosto; sem rosto em {no_face / index:.1%}):")
    print(format_report(cm_video, names))
    print(f"\nmacro-F1: pelo vídeo {video_scores['macro_f1']:.3f}, direto nos crops {direct_scores['macro_f1']:.3f}")
    print(f"saídas: {out}, {out.with_suffix('.csv').name}, {out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
