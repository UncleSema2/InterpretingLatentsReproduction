# Held-out GPT-2 results

Accuracy is shown in percent. Differences and 95% paired bootstrap intervals use percentage points.

| Run | n | Six thoughts | Zero thoughts | Paired difference [95% CI] | McNemar p | Paper six / zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ProsQA Coconut | 500 | 91.20% | 91.00% | +0.20 [+0.00, +0.60] | 1 | 98.0 / 97.8 |
| ProsQA PaT | 500 | 96.20% | 96.40% | -0.20 [-0.60, +0.00] | 1 | 95.4 / 95.6 |
| GSM8K-Aug Coconut | 1319 | 34.12% | 8.49% | +25.63 [+23.12, +28.21] | 3.109e-76 | 35.7 / 7.7 |

![bfs](./bfs.svg)

![thought-removal](./thought-removal.svg)

![subspaces-test](./subspaces-test.svg)

![subspaces-valid](./subspaces-valid.svg)
