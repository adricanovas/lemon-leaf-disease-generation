# lemon-leaf-disease-generation

Attribute-conditioned synthetic data for the Lemon Leaf Dataset (LLD):
audit of the acquisition confound, then coverage-targeted generation.

- **Empieza por `ESTADO.md`** — estado, resultados verificados y qué falta.
- `docs/revision_generacion_sintetica_limonero.md` — revisión de viabilidad y diseño experimental.
- `src/audit/` — auditoría C1 (cobertura, JPEG/DQT, nota manuscrita, sondas sin píxeles de hoja).
- `results/tables/` — salidas de la auditoría (CSV + markdown).

```bash
python3 -m pip install --user -r requirements.txt
python3 src/audit/coverage.py        # 2 s
python3 src/audit/jpeg_dqt.py        # 50 s
python3 src/audit/zero_pixel_probe.py    # 20 min, lanzar en background
python3 src/audit/note_probe.py          # 12 min, lanzar en background
python3 src/audit/leaf_background_probe.py  # 15 min, lanzar en background
```

Dataset (`Lemon/`, 12 GB) is gitignored; place it next to this README.
