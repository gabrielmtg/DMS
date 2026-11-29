"""Revisão visual dos rótulos dos crops de celular.

O rótulo do dataset vale para o vídeo inteiro, mas em boa parte dos quadros a ação não
aparece no crop (copo no colo, celular escondido atrás da cabeça). A revisão marca esses
quadros para descarte.

    grids  gera grades numeradas, um rótulo por grade, em ordem de vídeo e quadro
    apply  lê as decisões e grava review.csv e index_clean.csv

decisions.json: {"<grade>": [índices descartados, ...]}. Toda grade precisa de uma
entrada, mesmo vazia, para nada passar sem ser revisado.

Critério (na dúvida, descarta):
    phone_call   mantém se o celular aparece no crop, na orelha ou na mão
    drinking     mantém se aparece copo ou garrafa
    hair_makeup  mantém se a mão está no cabelo, rosto ou cabeça, ou se aparece maquiagem
    normal       descarta se aparece celular, copo ou mão no rosto ou na cabeça
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from dms_train.phone_data import INDEX_COLUMNS, read_index


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def make_grids(args) -> None:
    rows = read_index(args.data)
    order = sorted(
        rows,
        key=lambda r: (r["class"], r["label"], int(r["subject"].lstrip("S") or 0), r["video"], int(r["frame"])),
    )
    by_label: dict[str, list[dict]] = {}
    for row in order:
        by_label.setdefault(row["label"], []).append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    grids, per = {}, args.cols * args.rows
    for label, items in by_label.items():
        for start in range(0, len(items), per):
            chunk = items[start : start + per]
            name = f"{slug(chunk[0]['class'])}__{slug(label)}__{start // per:02d}"
            tiles = []
            for i, row in enumerate(chunk):
                tile = cv2.resize(cv2.imread(str(args.data / row["crop"])), (args.tile, args.tile), interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (24, 16), (0, 0, 0), -1)
                cv2.putText(tile, str(i), (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(tile)
            tiles += [np.zeros_like(tiles[0])] * (per - len(tiles))
            grid = np.vstack([np.hstack(tiles[r * args.cols : (r + 1) * args.cols]) for r in range(args.rows)])
            cv2.imwrite(str(args.out / f"{name}.png"), grid)
            grids[name] = {"class": chunk[0]["class"], "label": label, "crops": [row["crop"] for row in chunk]}
    (args.out / "grids.json").write_text(json.dumps(grids, indent=1))
    print(f"{len(grids)} grades em {args.out}")


def apply_decisions(args) -> None:
    grids = json.loads((args.review / "grids.json").read_text())
    decisions = json.loads((args.review / "decisions.json").read_text())
    missing = sorted(set(grids) - set(decisions))
    if missing:
        raise SystemExit(f"grades sem decisão ({len(missing)}): {missing[:5]}...")
    unknown = sorted(set(decisions) - set(grids))
    if unknown:
        raise SystemExit(f"decisões para grades que não existem: {unknown}")

    drop = set()
    for name, indices in decisions.items():
        crops = grids[name]["crops"]
        bad = [i for i in indices if not 0 <= i < len(crops)]
        if bad:
            raise SystemExit(f"{name}: índices fora da grade {bad}")
        drop.update(crops[i] for i in indices)

    rows = read_index(args.data)
    kept = [row for row in rows if row["crop"] not in drop]
    with open(args.data / "review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["crop", "keep"])
        writer.writerows([row["crop"], int(row["crop"] not in drop)] for row in rows)
    with open(args.data / "index_clean.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in INDEX_COLUMNS} for row in kept)

    splits_path = args.data / "splits.json"
    split_of = {}
    if splits_path.exists():
        split_of = {s: name for name, subjects in json.loads(splits_path.read_text()).items() for s in subjects}
    before = Counter((split_of.get(r["subject"], "-"), r["class"]) for r in rows)
    after = Counter((split_of.get(r["subject"], "-"), r["class"]) for r in kept)
    labels_before, labels_after = Counter(r["label"] for r in rows), Counter(r["label"] for r in kept)
    print(f"mantidos {len(kept)} de {len(rows)} crops\n")
    print(f"{'split':<7}{'classe':<14}{'antes':>7}{'depois':>8}")
    for key in sorted(before):
        print(f"{key[0]:<7}{key[1]:<14}{before[key]:>7}{after[key]:>8}")
    print(f"\n{'rótulo':<24}{'antes':>7}{'depois':>8}{'mantido':>9}")
    for label in sorted(labels_before):
        b, a = labels_before[label], labels_after[label]
        print(f"{label:<24}{b:>7}{a:>8}{a / b:>9.0%}")
    print(f"\n{args.data / 'index_clean.csv'} e {args.data / 'review.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    grids = sub.add_parser("grids", help="gera as grades para revisar")
    grids.add_argument("--data", required=True, type=Path)
    grids.add_argument("--out", required=True, type=Path)
    grids.add_argument("--cols", type=int, default=8)
    grids.add_argument("--rows", type=int, default=8)
    grids.add_argument("--tile", type=int, default=120)
    grids.set_defaults(func=make_grids)
    apply = sub.add_parser("apply", help="aplica decisions.json e grava index_clean.csv")
    apply.add_argument("--data", required=True, type=Path)
    apply.add_argument("--review", required=True, type=Path, help="pasta com grids.json e decisions.json")
    apply.set_defaults(func=apply_decisions)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
