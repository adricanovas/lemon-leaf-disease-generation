#!/usr/bin/env python3
"""C1-d (GPU): la version sin proxy del probe de la nota manuscrita.

`note_probe.py` mide la fuga de etiqueta con una logistica sobre 40x40 gris +
bordes: da el orden de magnitud, no el numero que va al paper. Este script hace
el mismo experimento con una CNN preentrenada (ResNet18/ImageNet) sobre los
recortes de la nota a 224x224, 5-fold estratificado, y escribe
results/tables/note_cnn.csv / .md.

Entrada: results/tables/note_boxes.csv, que produce note_probe.py en las 1.863
imagenes (por eso el job lleva --dependency=afterok:<note_probe>). Las cajas
estan en el frame de 768 px del lado largo, asi que se recortan con el mismo
`load_small` de note_probe.py: no hay reescalado que se pueda desincronizar.

Uso:
  python src/audit/note_cnn.py --dry-run     # solo recortes + montaje de control, sin torch
  python src/audit/note_cnn.py               # entrenamiento en GPU
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CLASS_ORDER, IMG_ROOT, OUT, SHORT, load_meta, md_table
from note_probe import load_small

SIZE = 224
SEED = 42
PAD = 0.10          # amplia la caja un 10 % a cada lado
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_crops(meta: pd.DataFrame, boxes: pd.DataFrame, verbose: bool = True):
    """Recorta la nota de cada imagen. Devuelve (X uint8 NxSIZExSIZEx3, y, ids)."""
    nb = boxes[boxes.note_found == 1].set_index("image_id")
    have = meta[meta.image_id.isin(nb.index)]
    X = np.zeros((len(have), SIZE, SIZE, 3), np.uint8)
    y, ids = [], []
    t0 = time.time()
    for i, rec in enumerate(have.itertuples()):
        b = nb.loc[rec.image_id]
        im = load_small(IMG_ROOT.parent / rec.relative_path)
        x0, y0, x1, y1 = int(b.x0), int(b.y0), int(b.x1), int(b.y1)
        dx, dy = int(PAD * (x1 - x0)), int(PAD * (y1 - y0))
        crop = im.crop((max(x0 - dx, 0), max(y0 - dy, 0),
                        min(x1 + dx, im.width), min(y1 + dy, im.height)))
        X[i] = np.asarray(crop.resize((SIZE, SIZE)), np.uint8)
        y.append(str(rec.label))
        ids.append(rec.image_id)
        if verbose and (i + 1) % 300 == 0:
            print(f"  recortes {i + 1}/{len(have)} ({time.time() - t0:.0f} s)", flush=True)
    if verbose:
        print(f"  recortes listos: {len(have)} en {time.time() - t0:.0f} s "
              f"({X.nbytes / 1e6:.0f} MB en RAM)", flush=True)
    return X, np.array(y), ids


def montage(X: np.ndarray, y: np.ndarray, path: Path, n: int = 16) -> None:
    """Rejilla de control 4x4 para mirar a ojo que el recorte es la nota."""
    from PIL import Image
    k = min(n, len(X))
    idx = np.linspace(0, len(X) - 1, k).astype(int)
    grid = Image.new("RGB", (4 * SIZE, ((k + 3) // 4) * SIZE), "white")
    for j, i in enumerate(idx):
        grid.paste(Image.fromarray(X[i]), ((j % 4) * SIZE, (j // 4) * SIZE))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    print("montaje:", path, "| clases:", ", ".join(sorted(set(y[idx]))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "resnet34", "efficientnet_b0"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-detected", type=float, default=0.5,
                    help="aborta si note_probe detecto la nota en menos de esta fraccion")
    args = ap.parse_args()

    boxes = pd.read_csv(OUT / "tables" / "note_boxes.csv")
    meta = load_meta()
    print(f"note_boxes.csv: {len(boxes)} filas, nota detectada "
          f"{boxes.note_found.mean() * 100:.1f} %", flush=True)
    rate = float(boxes.note_found.mean())
    if rate < args.min_detected:
        raise SystemExit(f"ABORTO: la nota solo aparece en el {rate * 100:.1f} % de las "
                         f"imagenes; revisa note_probe antes de entrenar sobre estos recortes.")

    X, y, ids = build_crops(meta, boxes)
    montage(X, y, OUT / "figures" / "note_crops_check.png")

    if args.dry_run:
        montage(X, y, OUT / "figures" / "note_crops_check.png")
        print("brillo medio por canal:", X.reshape(-1, 3).mean(0).round(1))
        print("min/max pixel:", int(X.min()), int(X.max()))
        print("recortes por clase:", pd.Series(y).value_counts().to_dict())
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, recall_score)
    from sklearn.model_selection import StratifiedKFold
    import torchvision.models as tvm

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    classes = [c for c in CLASS_ORDER if c in set(y)]
    cidx = {c: i for i, c in enumerate(classes)}
    yi = np.array([cidx[c] for c in y])
    Xf = X.astype(np.float32) / 255.0
    Xf = (Xf - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    Xt = torch.from_numpy(Xf.transpose(0, 3, 1, 2)).contiguous()   # N,C,H,W
    yt = torch.from_numpy(yi).long()

    WEIGHTS = {
        "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
        "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
    }

    def make_model():
        fn, w = WEIGHTS[args.backbone]
        m = fn(weights=w)
        head = m.fc if hasattr(m, "fc") else m.classifier[1]
        new_head = nn.Linear(head.in_features, len(classes))
        if hasattr(m, "fc"):
            m.fc = new_head
        else:
            m.classifier[1] = new_head
        return m.to(dev)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    pred = np.empty_like(yi)
    t0 = time.time()
    for fold, (tr, te) in enumerate(skf.split(Xt, yi), 1):
        model = make_model()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        n = len(tr)
        for ep in range(args.epochs):
            model.train()
            perm = torch.from_numpy(np.random.permutation(n))
            run = 0.0
            for s in range(0, n, args.batch):
                idx = tr[perm[s:s + args.batch].numpy()]
                xb = Xt[idx].to(dev, non_blocking=True)
                yb = yt[idx].to(dev, non_blocking=True)
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[3])          # espejo horizontal
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
                run += loss.item() * len(idx)
            sched.step()
            print(f"  fold {fold} ep {ep + 1}/{args.epochs} loss {run / n:.4f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        model.eval()
        with torch.no_grad():
            p = []
            for s in range(0, len(te), 128):
                idx = te[s:s + 128]
                p.append(model(Xt[idx].to(dev)).argmax(1).cpu().numpy())
        pred[te] = np.concatenate(p)
        print(f"  fold {fold} acc {(pred[te] == yi[te]).mean():.4f}", flush=True)

    true_lab = [classes[i] for i in yi]
    pred_lab = [classes[i] for i in pred]
    res = pd.DataFrame([{
        "n": len(yi), "n_classes": len(classes), "model": f"{args.backbone}-imagenet",
        "accuracy": accuracy_score(true_lab, pred_lab),
        "macro_f1": f1_score(true_lab, pred_lab, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(true_lab, pred_lab),
    }])
    rec = recall_score(true_lab, pred_lab, average=None, labels=classes, zero_division=0)
    pc = pd.DataFrame({"class": [SHORT[c] for c in classes], "note_cnn_recall": rec})
    tdir = OUT / "tables"
    pd.DataFrame({"image_id": ids, "true": true_lab, "pred": pred_lab}).to_csv(
        tdir / "note_cnn_preds.csv", index=False)
    res.to_csv(tdir / "note_cnn.csv", index=False)
    pc.round(3).to_csv(tdir / "note_cnn_per_class.csv", index=False)
    md = [f"Nota manuscrita, clasificador CNN ({args.backbone}-ImageNet, {SIZE} px, "
          f"{args.folds} folds) sobre {len(yi)} recortes, {len(classes)} clases.\n",
          f"Referencia: azar {100 / len(classes):.1f} %.\n",
          md_table(res), "", md_table(pc.round(3))]
    (tdir / "note_cnn.md").write_text("\n".join(md))
    print(res.round(4).to_string(index=False))
    print(pc.round(3).to_string(index=False))
    print(f"tiempo total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
