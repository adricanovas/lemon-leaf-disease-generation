Chance 9.1 %, majority 25.0 %. Margins: a colour-heuristic leaf mask, so the
background-only number is a LOWER bound for a proper segmentation.

| condition | accuracy | macro_f1 | balanced_acc | macro_recall |
| :--- | :--- | :--- | :--- | :--- |
| full | 0.894 | 0.764 | 0.759 | 0.759 |
| leaf_only | 0.741 | 0.602 | 0.623 | 0.623 |
| bg_only | 0.870 | 0.714 | 0.714 | 0.714 |

| class | full | leaf_only | bg_only |
| :--- | :--- | :--- | :--- |
| Healthy | 0.972 | 0.803 | 0.974 |
| Thrips | 0.890 | 0.552 | 0.808 |
| RedMite | 0.960 | 0.900 | 0.968 |
| Cotonet | 0.991 | 0.911 | 0.973 |
| Aphid | 0.954 | 0.832 | 1.000 |
| Mg | 0.859 | 0.734 | 0.797 |
| Fe | 0.722 | 0.643 | 0.609 |
| LeafMiner | 0.817 | 0.663 | 0.837 |
| N | 0.622 | 0.622 | 0.635 |
| Mn | 0.362 | 0.191 | 0.255 |
| Zn | 0.200 | 0.000 | 0.000 |