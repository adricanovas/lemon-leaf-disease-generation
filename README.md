# lemon-leaf-disease-generation

Code and results for the paper *Coverage, Not Counts: Auditing Acquisition Shortcuts Before
Synthetic Augmentation in Lemon Leaf Disorder Recognition* (Adrián Cánovas-Rodríguez,
University of Murcia; under submission).

The repository audits the acquisition shortcuts of the Lemon Leaf Disease dataset (LLD) and
then measures which kind of synthetic data fills a class that exists in a single acquisition
campaign, under leave-one-campaign-out (LOCO) evaluation.

## What the code does

1. **Audit of acquisition shortcuts**: coverage of campaign × device × orchard × sector cells,
   JPEG quantisation fingerprint, zero-pixel predictors, handwritten note leak, and
   leaf-only vs. background-only classification with SAM 2 masks.
2. **Synthetic augmentation** for the minority class Cotonet, evaluated with LOCO and 10 seeds:
   SDXL + LoRA (full frame and leaf crops), LoRA inpainting on real backgrounds, copy-paste of
   real SAM-2-segmented leaves, a wrong-class montage control, re-sampling and mixup baselines,
   and a leak-free replication on two tail classes (leaf miner, aphid).

## Dataset

LLD: 1,863 JPEG images, 11 classes, 5 campaigns. It is not included (12 GB). Place it in
`Lemon/` at the repository root (`Lemon/metadata.csv` and `Lemon/images/`). Dataset
descriptor: `canovas2026lld` (link to be added).

## Layout

| Path | Content |
|---|---|
| `src/audit/` | `coverage.py` (attribute coverage); `jpeg_dqt.py` (JPEG quantisation tables); `zero_pixel_probe.py` (no-leaf-pixel predictors); `note_probe.py`, `note_cnn.py` (handwritten note leak, linear proxy and ResNet-18); `note_masked_probe.py` (masking the note); `leaf_mask_sam.py` (SAM 2 leaf masks); `leaf_background_probe.py` (leaf-only vs. background-only); `bootstrap_ci.py` (bootstrap intervals); `common.py`, `note_mask_util.py` (helpers); `diagnose_sam_choice.py` (debugging) |
| `src/gen/` | `prepare_gen_dataset.py` (leaf crops / frames + attribute captions); `train_lora_sdxl.py` (SDXL LoRA); `lora_util.py` (LoRA loading with verification); `check_lora.py` (smoke test with and without the adapter); `sample_lora.py` (sampling + JPEG re-encoding per device); `make_inpaint.py` (LoRA inpainting on real backgrounds); `make_copypaste.py` (copy-paste baseline, `--strict` for leak-free donors); `eval_synthetic.py` (ResNet-18 LOCO / random 5-fold evaluation, doses, seeds, per-image predictions); `summarise_synth.py`, `control_analysis.py`, `eval_sweep.py` (aggregation, controls, paired Wilcoxon + Holm + bootstrap); `gpu_report.py` |
| `src/figures/` | `fig_examples.py`, `fig_dose_tail.py`, `style.py` |
| `scripts/make_figures.sh` | Rebuilds the result tables and both paper figures from the raw outputs |
| `jobs/` | Slurm scripts used on the authors' cluster. Partition names and resources are cluster-specific; submit from the repository root; `run_task.sh` maps array indices to experiments; the `PY` environment variable selects the interpreter |
| `results/tables/` | Per-task sweep CSVs (`dose_*.csv`), aggregated tables (`synth_dose.csv`, `controls.csv`, `sweep_eval.md`) and audit outputs |
| `results/preds/` | Per-image predictions of the LOCO fold that holds out C5, for every seed |

## Reproducing the figures (CPU only)

```bash
pip install -r requirements-figures.txt
bash scripts/make_figures.sh
```

`PY` selects the Python interpreter and `PAPER_FIG_DIR` the PDF output directory; PNG
previews go to `results/figures/`. No plotted value is typed in the code: the script rebuilds
`synth_dose.csv`, `controls.csv` and `sweep_eval.md` from the per-task CSVs and per-image
predictions before plotting. `fig_dose_tail.py` needs only `results/`; `fig_examples.py` also
needs `Lemon/`, `masks/leaf/` (from `src/audit/leaf_mask_sam.py`) and a few samples per arm in
`gen/samples/*/png` (from `sample_lora.py`, `make_inpaint.py` and `make_copypaste.py`).

## Audit on CPU

```bash
python src/audit/coverage.py
python src/audit/jpeg_dqt.py
python src/audit/zero_pixel_probe.py
python src/audit/note_probe.py
python src/audit/leaf_background_probe.py
```

The last three take 10–20 min each.

## Model weights

Weights are not included. SDXL base 1.0 and SDXL inpainting are expected in `~/models/sdxl`
and `~/models/sdxl_inpaint` (override with `--model`); the SAM 2 hiera-tiny checkpoint in
`~/models/sam2`.

## Requirements

`requirements.txt` pins the versions used for the paper (Python 3.12), split into a CPU part
and a GPU part.

## Important notes

- The diffusion results come from LoRA adapters verified to be loaded (`src/gen/lora_util.py`).
  An earlier batch, sampled by mistake with the SDXL base model, is excluded from `results/`.
- Cotonet exists only in campaign C5, so every Cotonet generator is built from images of the
  held-out fold: the Cotonet numbers are an optimistic upper bound. The leak-free evidence is
  the tail-class replication (`make_copypaste.py --strict`).
- Under LOCO, report target precision and false alarms, not recall alone: in the C5 fold a
  model that predicts Cotonet for every image has recall 1.
- Code comments are partly in Spanish.

## Citation

Citation to be updated after review.

```bibtex
@misc{canovas2026coverage,
  title  = {Coverage, Not Counts: Auditing Acquisition Shortcuts Before Synthetic
            Augmentation in Lemon Leaf Disorder Recognition},
  author = {C{\'a}novas-Rodr{\'i}guez, Adri{\'a}n},
  year   = {2026},
  note   = {Under submission}
}
```

## License

MIT for the code (see `LICENSE`). The dataset is distributed under its own license.
