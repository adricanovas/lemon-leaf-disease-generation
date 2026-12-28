# lemon-leaf-disease-generation

Code and results for the paper *Beyond Class Imbalance in Synthetic Data Generation for Lemon
Leaf Disorder Recognition*, by Adrián Cánovas-Rodríguez, Miguel A. González-Illán, Maria Fernanda García-Cruz, Aurora González-Vidal, Miguel A. Zamora-Izquierdo and Antonio F. Skarmeta (Department of Information and Communication Engineering,
University of Murcia). Under review.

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

LLD: 1,863 JPEG images, 11 classes, 5 campaigns, deposited on Zenodo:
[10.5281/zenodo.24279191](https://doi.org/10.5281/zenodo.24279191). Access to the files is
restricted while the dataset descriptor is under review. The images are not included here (12 GB):
place them in `Lemon/` at the repository root (`Lemon/metadata.csv` and `Lemon/images/`). The class
called Cotonet in this code and in the paper is named `Mealybug` in the Zenodo release.

## Layout

| Path | Content |
|---|---|
| `src/audit/` | `coverage.py` (attribute coverage); `jpeg_dqt.py` (JPEG quantisation tables); `zero_pixel_probe.py` (no-leaf-pixel predictors); `note_probe.py`, `note_cnn.py` (handwritten note leak, linear proxy and ResNet-18); `note_masked_probe.py` (masking the note); `leaf_mask_sam.py` (SAM 2 leaf masks); `leaf_background_probe.py` (leaf-only vs. background-only); `bootstrap_ci.py` (bootstrap intervals); `common.py`, `note_mask_util.py` (helpers); `diagnose_sam_choice.py` (debugging) |
| `src/gen/` | `prepare_gen_dataset.py` (leaf crops / frames + attribute captions); `train_lora_sdxl.py` (SDXL LoRA); `lora_util.py` (LoRA loading with verification); `check_lora.py` (smoke test with and without the adapter); `sample_lora.py` (sampling + JPEG re-encoding per device); `make_inpaint.py` (LoRA inpainting on real backgrounds); `make_copypaste.py` (copy-paste baseline, `--strict` for leak-free donors); `eval_synthetic.py` (ResNet-18 LOCO / random 5-fold evaluation, doses, seeds, per-image predictions); `summarise_synth.py`, `control_analysis.py`, `eval_sweep.py` (aggregation, controls, paired Wilcoxon + Holm + bootstrap); `tail_by_campaign.py` (tail classes per held-out campaign: recall, precision and false alarms); `gpu_report.py` |
| `src/figures/` | `fig_examples.py`, `fig_recall_fa.py`, `style.py` |
| `scripts/make_figures.sh` | Rebuilds the result tables and both paper figures from the raw outputs |
| `jobs/` | Slurm scripts used on the authors' cluster. Partition names and resources are cluster-specific; submit from the repository root; `run_task.sh` maps array indices to experiments; the `PY` environment variable selects the interpreter |
| `results/tables/` | Per-task sweep CSVs (`dose_*.csv`), aggregated tables (`synth_dose.csv`, `controls.csv`, `sweep_eval.md`) and audit outputs |
| `results/preds/` | Per-image predictions of the LOCO fold that holds out C5, for every seed |
| `results/preds_tail/` | Per-image predictions of the tail-class experiment (leaf miner, aphid), for every held-out campaign and seed |

## Reproducing the figures (CPU only)

```bash
pip install -r requirements-figures.txt
bash scripts/make_figures.sh
```

`PY` selects the Python interpreter and `PAPER_FIG_DIR` the PDF output directory; PNG
previews go to `results/figures/`. No plotted value is typed in the code: the recall/false-alarm
figure is computed from the per-image predictions in `results/preds/`. `fig_examples.py` also needs
`Lemon/`, `masks/leaf/` (from `src/audit/leaf_mask_sam.py`) and a few samples per arm in
`gen/samples/*/png` (from `sample_lora.py`, `make_inpaint.py` and `make_copypaste.py`).

## Tail classes per campaign

```bash
python src/gen/tail_by_campaign.py
```

It reads `results/preds_tail/` and writes `results/tables/tail_by_campaign.csv` and `.md`, the source
of the tail-class table of the paper. The predictions come from `jobs/array_tail_preds.sbatch`, with
donor leaves and backgrounds that exclude the held-out campaign.

## Synthetic training sets

The synthetic images are not included. They are regenerated from the dataset with
`prepare_gen_dataset.py`, `train_lora_sdxl.py` and `sample_lora.py` (SDXL + LoRA), `make_inpaint.py`
(inpainting) and `make_copypaste.py` (copy-paste and wrong-class montage); the arguments used are in
`jobs/`.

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
  held-out campaign and its recall and precision are upper bounds. Transfer to an unseen campaign is
  measured on the tail classes (`make_copypaste.py --strict`).
- Under LOCO, report target precision and false alarms, not recall alone: in the C5 fold a
  model that predicts Cotonet for every image has recall 1.
- Code comments are partly in Spanish.

## Citation

Citation to be updated after review.

```bibtex
@misc{canovas2026beyond,
  title  = {Beyond Class Imbalance in Synthetic Data Generation for Lemon Leaf Disorder
            Recognition},
  author = {C{\'a}novas-Rodr{\'i}guez, Adri{\'a}n and Gonz{\'a}lez-Ill{\'a}n, Miguel A. and
            Garc{\'i}a-Cruz, Maria Fernanda and Gonz{\'a}lez-Vidal, Aurora and
            Zamora-Izquierdo, Miguel A. and Skarmeta, Antonio F.},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT for the code (see `LICENSE`). The dataset is distributed under its own license.
