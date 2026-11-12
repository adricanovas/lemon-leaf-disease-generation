#!/usr/bin/env python3
"""¿el sintético corrige el desbalance o reproduce el atajo? (evaluación C-síntesis)

Dos protocolos, porque la auditoría deja claro que el aleatorio infla todo:

  A  random5 : 5-fold estratificado, el que usa la literatura.
  B  loco    : leave-one-campaign-out. Cotonet vive sólo en C5, así que en 4 de los
               5 folds NO hay Cotonet real en entrenamiento: el sintético es la única
               fuente. Es el test duro y el que decide el paper.

Armas (`--arm`):
  synth     real + r × n_real_en_train imágenes sintéticas de la clase objetivo (difusión,
            copiar-pegar o inpainting: el script no distingue, sólo lee el directorio).
  repeat    real + r × n_real_en_train imágenes REALES de la clase objetivo remuestreadas
            con reemplazo. Es el baseline no generativo más tonto y el que hay que batir.
  mixup     real sin añadir filas, con mixup (Beta(a,a)) en cada batch de entrenamiento.

Fuga de test (`--synth-per-fold`): cuando el sintético se fabrica pegando hojas reales,
el directorio de sintéticas tiene que ser distinto en cada fold y haberse generado sin
la campaña de test (`gen/samples/<tag>_<target>_nocamp<C>/png`).

Coste (esto importa en un clúster con billing):
  - El dataset real se cachea en disco (`--cache-prefix`, por defecto gen/cache/lld224):
    decodificar 1.863 JPEG a 224 px cuesta ~150 s de CPU y se repetía en cada job. Con
    caché, cada job arranca en <2 s.
  - Las imágenes viven en la GPU como uint8 (280 MB) y se normalizan por batch allí: el
    H2D es 4× menor que enviando float32 y la GPU no espera a numpy.
  - `--bs` sube el batch para llenar la GPU (ResNet18 a 224 px no necesita más de ~4 GB
    de VRAM con bs=256).
  - `--device auto` cae a cpu si no hay GPU, para poder perfilar en la partición cpu.

Uso: python src/gen/eval_synthetic.py --target Cotonet --synth gen/samples/cotonet/png \
        --ratios 0.5 1 2 --seeds 42 43 44 --folds 5 --protocol both
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
from common import CLASS_ORDER, IMG_ROOT, OUT, ROOT, load_meta  # noqa: E402

SIZE = 224


def _square(im: Image.Image, size: int = SIZE) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    im = im.convert("RGB").crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return im.resize((size, size), Image.BILINEAR)


def load_real(meta: pd.DataFrame, crops_dir: Path | None = None,
              cache_prefix: str = "", verbose: bool = True
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reales a 224 px, con caché en disco. La caché guarda también los image_id para
    invalidarse sola si cambia el subconjunto (p.ej. --real-crops)."""
    y = meta.label.astype(str).values
    camp = meta.campaign.astype(str).values
    tag = "frames" if crops_dir is None else "crops"
    cache = ROOT / cache_prefix if cache_prefix else None
    if cache is not None:
        f = cache / f"real_{tag}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            # los ids se guardan como un único string: un array de object no se puede
            # releer con allow_pickle=False, y pickle aquí no hace falta
            if str(z["ids"]) == "|".join(meta.image_id.astype(str).tolist()):
                if verbose:
                    print(f"  caché {f.relative_to(ROOT)}: {z['X'].shape}", flush=True)
                return z["X"], y, camp
    X = np.zeros((len(meta), SIZE, SIZE, 3), np.uint8)
    t0 = time.time()
    for i, rec in enumerate(meta.itertuples()):
        p = (crops_dir / f"{rec.image_id}.png") if crops_dir else (IMG_ROOT.parent / rec.relative_path)
        im = Image.open(p)
        im.draft("RGB", (SIZE * 2, SIZE * 2))       # obligatorio: 5472×3648 sin draft = 10×
        X[i] = np.asarray(_square(im), np.uint8)
        if verbose and (i + 1) % 400 == 0:
            print(f"  reales {i + 1}/{len(meta)} ({time.time() - t0:.0f} s)", flush=True)
    if verbose:
        print(f"  fuente real: {crops_dir if crops_dir else 'frame completo'} "
              f"({len(meta)} en {time.time() - t0:.0f} s)", flush=True)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(cache / f"real_{tag}.npz", X=X,
                 ids=np.array("|".join(meta.image_id.astype(str).tolist())))
    return X, y, camp


def load_synth(paths: list[Path], cache_dir: Path | None = None, tag: str = "") -> np.ndarray:
    if cache_dir is not None and tag:
        f = cache_dir / f"synth_{tag.replace('/', '_')}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            if len(z["X"]) == len(paths):
                return z["X"]
    X = np.zeros((len(paths), SIZE, SIZE, 3), np.uint8)
    for i, p in enumerate(paths):
        X[i] = np.asarray(_square(Image.open(p).convert("RGB")), np.uint8)
    if cache_dir is not None and tag:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_dir / f"synth_{tag.replace('/', '_')}.npz", X=X)
    return X


def make_model(n_classes: int):
    import torch.nn as nn
    import torchvision.models as tvm
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def pick_device(which: str = "auto"):
    import torch
    if which == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_eval(Xtr, ytr, Xte, yte, classes, epochs, seed, target, verbose=False,
               dump=None, mixup_alpha=0.0, bs=128, device="auto", profile=False):
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    dev = pick_device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    cidx = {c: i for i, c in enumerate(classes)}
    ytr_i = np.array([cidx[c] for c in ytr])
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(X, y=None):
        # uint8 en VRAM (280 MB) y normalización por batch: 4× menos tráfico que float32
        t = torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).contiguous()
        t = t.to(dev, non_blocking=True)
        return (t, torch.from_numpy(y).long().to(dev)) if y is not None else t

    t0 = time.time()
    Xtr_t, ytr_t = prep(Xtr, ytr_i)
    Xte_t = prep(Xte)
    t_prep = time.time() - t0

    model = make_model(len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr_t)
    t_train = 0.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        te = time.time()
        for s in range(0, n, bs):
            idx = perm[s:s + bs].to(dev, non_blocking=True)
            xb = Xtr_t[idx].float().div_(255.0).sub_(mean).div_(std)
            yb = ytr_t[idx]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            if mixup_alpha > 0.0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                pb = torch.randperm(len(xb), device=dev)
                xb = lam * xb + (1.0 - lam) * xb[pb]
                out = model(xb)
                loss = lam * F.cross_entropy(out, yb, label_smoothing=0.05) \
                    + (1.0 - lam) * F.cross_entropy(out, yb[pb], label_smoothing=0.05)
            else:
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        t_train += time.time() - te
        if verbose:
            print(f"    ep {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)

    model.eval()
    te = time.time()
    preds = []
    with torch.no_grad():
        for s in range(0, len(Xte_t), 256):
            xb = Xte_t[s:s + 256].float().div_(255.0).sub_(mean).div_(std)
            preds.append(model(xb).argmax(1).cpu().numpy())
    t_eval = time.time() - te
    pred_i = np.concatenate(preds)
    pred = np.array([classes[i] for i in pred_i])
    if dump is not None:
        pd.DataFrame({"true": yte, "pred": pred}).to_csv(dump, index=False)
    present = [c for c in classes if (yte == c).any()]
    out = {
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "accuracy": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, average="macro", labels=present, zero_division=0),
        "target_recall": float(recall_score(yte, pred, average=None, labels=present,
                                            zero_division=0)[present.index(target)]
                               ) if target in present else np.nan,
        "target_n_test": int((yte == target).sum()),
    }
    if profile:
        out.update({"dev": str(dev), "bs": bs, "t_prep_s": round(t_prep, 1),
                    "t_train_s": round(t_train, 1), "t_eval_s": round(t_eval, 1),
                    "imgs_per_s": round(epochs * n / t_train, 1) if t_train else np.nan})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Cotonet")
    ap.add_argument("--synth", default="gen/samples/cotonet/png")
    ap.add_argument("--arm", default="synth", choices=["synth", "repeat", "mixup"])
    ap.add_argument("--synth-per-fold", action="store_true",
                    help="busca gen/samples/<tag>_<target>_nocamp<C>/png para cada fold LOCO")
    ap.add_argument("--synth-tag", default="")
    ap.add_argument("--mixup-alpha", type=float, default=0.4)
    ap.add_argument("--ratios", nargs="*", type=float, default=[0.0, 1.0])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--profile", action="store_true",
                    help="añade tiempos por fase e imágenes/s al CSV")
    ap.add_argument("--cache-prefix", default="gen/cache/lld224",
                    help="directorio de caché del dataset a 224 px (vacío = sin caché)")
    ap.add_argument("--protocol", default="both", choices=["random5", "loco", "both"])
    ap.add_argument("--max-synth", type=int, default=0)
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--campaigns", nargs="*", default=[],
                    help="limita los folds LOCO a estas campañas de test (p.ej. C1 C2 C3)")
    ap.add_argument("--dump-preds", action="store_true")
    ap.add_argument("--dump-all-seeds", action="store_true",
                    help="con --dump-preds, vuelca predicciones de TODAS las semillas "
                         "(sufijo _s<seed>) en vez de sólo la primera")
    ap.add_argument("--real-crops", default="")
    ap.add_argument("--out", default="results/tables/synth_eval.csv")
    args = ap.parse_args()

    from sklearn.model_selection import StratifiedKFold

    if args.arm == "mixup" and args.ratios != [0.0, 1.0]:
        args.ratios = [1.0]          # mixup no es una dosis: un solo entrenamiento
    meta = load_meta()
    crops = (ROOT / args.real_crops) if args.real_crops else None
    if crops is not None:
        have = [f.stem for f in crops.glob("*.png")]
        meta = meta[meta.image_id.isin(have)]
        print(f"reales con recorte: {len(meta)}", flush=True)
    X, y, camp = load_real(meta, crops, args.cache_prefix)
    cache_dir = (ROOT / args.cache_prefix) if args.cache_prefix else None

    cache: dict[str, np.ndarray] = {}

    def synth_pool(tag: str) -> np.ndarray:
        sdir = ROOT / tag if not Path(tag).is_absolute() else Path(tag)
        if tag not in cache:
            paths = sorted(sdir.glob("*.png"))
            if args.max_synth:
                paths = paths[: args.max_synth]
            print(f"  [{tag}] {len(paths)} sintéticas", flush=True)
            cache[tag] = (load_synth(paths, cache_dir, tag) if paths
                          else np.zeros((0, SIZE, SIZE, 3), np.uint8))
        return cache[tag]

    classes = [c for c in CLASS_ORDER if c in set(y)]
    protocols = ["random5", "loco"] if args.protocol == "both" else [args.protocol]
    rows = []
    for proto in protocols:
        if proto == "random5":
            splits = list(StratifiedKFold(n_splits=args.folds, shuffle=True,
                                          random_state=42).split(X, y))
            folds = [("random5", f + 1, tr, te) for f, (tr, te) in enumerate(splits)]
        else:
            folds = []
            for f, c in enumerate(sorted(set(camp)), 1):
                if args.campaigns and c not in args.campaigns:
                    continue
                te = np.where(camp == c)[0]
                tr = np.where(camp != c)[0]
                folds.append((f"loco:{c}", f, tr, te))
        if args.max_folds:
            folds = folds[: args.max_folds]
        for name, f, tr, te in folds:
            camp_test = name.split(":")[1] if ":" in name else ""
            if args.arm == "repeat":
                pool, pool_lbl = X[tr][y[tr] == args.target], args.target
            elif args.arm == "synth" and args.synth_per_fold:
                tag = f"gen/samples/{args.synth_tag or 'synth'}_{args.target}_nocamp{camp_test}/png"
                pool, pool_lbl = synth_pool(tag), args.target
            else:
                pool, pool_lbl = synth_pool(args.synth), args.target
            for r in args.ratios:
                if args.arm == "mixup":
                    r_eff, n_syn = float(r), 0     # etiqueta del brazo, no dosis
                else:
                    r_eff, n_syn = r, 0
                    if r > 0:
                        n_real_target = int((y[tr] == args.target).sum())
                        if args.arm == "synth" and n_real_target == 0:   # LOCO: no hay real
                            n_syn = int(round(r * len(pool)))
                        else:
                            n_syn = int(round(r * n_real_target))
                        n_syn = min(n_syn, len(pool))
                for seed in args.seeds:
                    if n_syn > 0:
                        rng = np.random.default_rng(seed)
                        pick = rng.choice(len(pool), size=n_syn,
                                          replace=(args.arm == "repeat"))
                        Xtr = np.concatenate([X[tr], pool[pick]])
                        ytr = np.concatenate([y[tr], np.array([pool_lbl] * len(pick))])
                    else:
                        Xtr, ytr = X[tr], y[tr]
                    t0 = time.time()
                    dump = None
                    if args.dump_preds and args.dump_all_seeds:
                        (OUT / "preds").mkdir(parents=True, exist_ok=True)
                        dump = OUT / "preds" / f"preds_{Path(args.out).stem}_f{f}_r{r}_s{seed}.csv"
                    elif args.dump_preds and seed == args.seeds[0]:
                        dump = OUT / f"preds_{Path(args.out).stem}_f{f}_r{r}.csv"
                    m = train_eval(Xtr, ytr, X[te], y[te], classes, args.epochs, seed,
                                   args.target, verbose=(len(args.seeds) == 1), dump=dump,
                                   mixup_alpha=(args.mixup_alpha if args.arm == "mixup" else 0.0),
                                   bs=args.bs, device=args.device, profile=args.profile)
                    m.update({"protocol": name, "fold": f, "ratio": r_eff, "seed": seed,
                              "n_synth": int(n_syn), "arm": args.arm,
                              "secs": round(time.time() - t0, 1)})
                    rows.append(m)
                    perf = f", {m['imgs_per_s']} img/s" if args.profile else ""
                    print(f"  {name:10s} f{f} r={r} seed={seed} n_syn={n_syn:4d} "
                          f"acc {m['accuracy']:.3f} f1 {m['macro_f1']:.3f} "
                          f"rec({args.target}) {m['target_recall']} "
                          f"[{m['secs']}s{perf}]", flush=True)
                    pd.DataFrame(rows).to_csv(OUT.parent / args.out, index=False)

    df = pd.DataFrame(rows)
    (OUT.parent / args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT.parent / args.out, index=False)
    print("\nresumen (media ± sd por protocolo y ratio):")
    g = df.groupby(["protocol", "ratio"]).agg(
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        rec=("target_recall", "mean"), rec_sd=("target_recall", "std"), n=("seed", "size"))
    print(g.round(3).to_string())
    # el nombre lleva el stem del --out: en un job array, varias tareas comparten process
    # y no pueden escribir el mismo resumen a la vez
    g.round(3).to_csv(OUT / f"synth_eval_summary_{Path(args.out).stem}.csv")


if __name__ == "__main__":
    main()
