Reference: chance 9.1 %, majority class 25.0 %.

| model | scheme | accuracy | macro_f1 | balanced_acc | worst_class_recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A_metadata | random5 | 0.659 | 0.381 | 0.428 | 0.000 |
| A_metadata | loco | 0.144 | 0.071 | 0.098 | 0.000 |
| B_image_stats | random5 | 0.483 | 0.317 | 0.323 | 0.000 |
| B_image_stats | loco | 0.050 | 0.038 | 0.040 | 0.000 |
| C_metadata+stats | random5 | 0.666 | 0.471 | 0.474 | 0.000 |
| C_metadata+stats | loco | 0.113 | 0.050 | 0.077 | 0.000 |

### Per-class recall (rows = true class)

| class | random5_recall_A_metadata | random5_recall_B_image_stats | random5_recall_C_metadata+stats | loco_recall_A_metadata | loco_recall_B_image_stats | loco_recall_C_metadata+stats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Healthy | 0.981 | 0.764 | 0.983 | 0.015 | 0.036 | 0.006 |
| Thrips | 0.461 | 0.350 | 0.521 | 0.129 | 0.104 | 0.211 |
| RedMite | 0.873 | 0.542 | 0.757 | 0.833 | 0.068 | 0.522 |
| Cotonet | 1.000 | 0.662 | 0.791 | 0.000 | 0.000 | 0.000 |
| Aphid | 0.702 | 0.466 | 0.641 | 0.000 | 0.053 | 0.000 |
| Mg | 0.664 | 0.383 | 0.648 | 0.000 | 0.000 | 0.000 |
| Fe | 0.000 | 0.200 | 0.330 | 0.000 | 0.043 | 0.009 |
| LeafMiner | 0.029 | 0.038 | 0.250 | 0.106 | 0.125 | 0.067 |
| N | 0.000 | 0.122 | 0.189 | 0.000 | 0.014 | 0.027 |
| Mn | 0.000 | 0.021 | 0.106 | 0.000 | 0.000 | 0.000 |
| Zn | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |