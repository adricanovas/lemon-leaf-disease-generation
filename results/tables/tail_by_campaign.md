# Tail classes per held-out campaign (%, mean over seeds)

| class | arm | test | n | seeds | recall | precision | false_alarms | accuracy | recall_sd | precision_sd | false_alarms_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aphid | copypaste | C1 | 7 | 10 | 48.6 | 20.1 | 35.9 | 25.1 | 19.3 | 11.2 | 16.3 |
| Aphid | copypaste | C2 | 88 | 10 | 48.6 | 31.0 | 20.4 | 50.1 | 24.3 | 7.7 | 9.8 |
| Aphid | copypaste | C3 | 36 | 10 | 98.1 | 9.5 | 68.0 | 22.9 | 4.5 | 1.4 | 12.1 |
| Aphid | mixup | C1 | 7 | 10 | 37.1 | 10.6 | 45.9 | 21.8 | 29.5 | 6.1 | 25.8 |
| Aphid | mixup | C2 | 88 | 10 | 41.5 | 35.0 | 15.3 | 50.1 | 27.9 | 13.9 | 11.6 |
| Aphid | mixup | C3 | 36 | 10 | 8.3 | 18.8 | 2.0 | 35.2 | 11.6 | 22.3 | 2.1 |
| Aphid | real only | C1 | 7 | 10 | 31.4 | 14.2 | 30.5 | 27.1 | 26.8 | 10.9 | 22.9 |
| Aphid | real only | C2 | 88 | 10 | 45.3 | 36.1 | 16.7 | 51.0 | 19.1 | 11.0 | 8.8 |
| Aphid | real only | C3 | 36 | 10 | 19.4 | 8.4 | 9.4 | 32.9 | 28.9 | 10.2 | 5.4 |
| Aphid | repeat | C1 | 7 | 10 | 35.7 | 12.9 | 33.9 | 22.7 | 23.6 | 8.3 | 22.8 |
| Aphid | repeat | C2 | 88 | 10 | 49.7 | 35.3 | 17.0 | 45.9 | 17.0 | 6.0 | 4.9 |
| Aphid | repeat | C3 | 36 | 10 | 19.4 | 10.8 | 12.4 | 40.2 | 24.8 | 11.7 | 15.5 |
| LeafMiner | copypaste | C1 | 11 | 10 | 53.6 | 98.9 | 0.2 | 30.8 | 19.4 | 3.5 | 0.8 |
| LeafMiner | copypaste | C2 | 29 | 10 | 74.1 | 20.6 | 18.5 | 51.2 | 4.9 | 7.4 | 8.1 |
| LeafMiner | copypaste | C3 | 53 | 10 | 79.8 | 32.9 | 24.1 | 34.9 | 13.2 | 13.5 | 17.7 |
| LeafMiner | copypaste | C4 | 5 | 10 | 44.0 | 17.7 | 3.6 | 42.7 | 32.4 | 15.1 | 2.5 |
| LeafMiner | copypaste | C5 | 6 | 10 | 60.0 | 8.3 | 21.7 | 12.6 | 11.7 | 8.6 | 13.9 |
| LeafMiner | mixup | C1 | 11 | 10 | 11.8 | 100.0 | 0.0 | 19.8 | 8.6 | 0.0 | 0.0 |
| LeafMiner | mixup | C2 | 29 | 10 | 68.3 | 31.7 | 12.7 | 52.2 | 13.1 | 16.0 | 11.9 |
| LeafMiner | mixup | C3 | 53 | 10 | 14.5 | 98.6 | 0.0 | 36.0 | 12.8 | 2.9 | 0.1 |
| LeafMiner | mixup | C4 | 5 | 10 | 38.0 | 11.9 | 4.1 | 41.1 | 42.6 | 15.7 | 4.9 |
| LeafMiner | mixup | C5 | 6 | 10 | 30.0 | 62.8 | 0.8 | 19.8 | 15.3 | 34.5 | 1.4 |
| LeafMiner | real only | C1 | 11 | 10 | 26.4 | 98.0 | 0.2 | 25.9 | 11.7 | 6.3 | 0.8 |
| LeafMiner | real only | C2 | 29 | 10 | 66.9 | 23.4 | 14.5 | 51.5 | 15.9 | 7.9 | 8.1 |
| LeafMiner | real only | C3 | 53 | 10 | 30.9 | 92.1 | 0.3 | 35.3 | 16.7 | 6.6 | 0.3 |
| LeafMiner | real only | C4 | 5 | 10 | 56.0 | 21.9 | 4.2 | 44.9 | 22.7 | 21.7 | 3.1 |
| LeafMiner | real only | C5 | 6 | 10 | 41.7 | 16.4 | 8.4 | 13.3 | 11.8 | 13.3 | 10.8 |
| LeafMiner | repeat | C1 | 11 | 10 | 23.6 | 100.0 | 0.0 | 22.7 | 18.3 | 0.0 | 0.0 |
| LeafMiner | repeat | C2 | 29 | 10 | 76.6 | 31.6 | 11.0 | 52.4 | 7.6 | 12.3 | 5.7 |
| LeafMiner | repeat | C3 | 53 | 10 | 30.4 | 93.2 | 0.3 | 38.7 | 13.4 | 4.6 | 0.4 |
| LeafMiner | repeat | C4 | 5 | 10 | 52.0 | 36.3 | 2.4 | 44.8 | 28.6 | 23.1 | 3.5 |
| LeafMiner | repeat | C5 | 6 | 10 | 50.0 | 29.2 | 9.5 | 14.2 | 11.1 | 30.2 | 15.8 |

## Mean over held-out campaigns

| class | arm | recall | precision | false_alarms | accuracy |
| --- | --- | --- | --- | --- | --- |
| Aphid | copypaste | 65.1 | 20.2 | 41.4 | 32.7 |
| Aphid | mixup | 29.0 | 21.5 | 21.1 | 35.7 |
| Aphid | real only | 32.1 | 19.6 | 18.8 | 37.0 |
| Aphid | repeat | 34.9 | 19.7 | 21.1 | 36.3 |
| LeafMiner | copypaste | 62.3 | 35.7 | 13.6 | 34.4 |
| LeafMiner | mixup | 32.5 | 61.0 | 3.5 | 33.8 |
| LeafMiner | real only | 44.4 | 50.4 | 5.5 | 34.2 |
| LeafMiner | repeat | 46.5 | 58.1 | 4.6 | 34.6 |
