# NeuralCore Lab — Automated Deep Learning Experiment Platform

**AI-assisted independent portfolio prototype · Agustín Marcelo Catalano Martins**

NeuralCore combines a fully executable NumPy neural network, mathematical gradient verification, automated optimizer benchmarking, a durable asynchronous experiment queue, and a web control plane. The model is trained on scikit-learn's bundled handwritten digits dataset (1,797 grayscale 8×8 images, ten classes); no API keys, GPU, or neural network library are required.

## Architecture

```mermaid
flowchart LR
  A[Web dashboard] --> B[HTTP JSON API]
  B --> C[SQLite job queue]
  C --> D[Background worker]
  D --> E[NumPy MLP]
  E --> F[Validation checkpoint selection]
  F --> G[Held-out evaluation]
  G --> H[Metrics and weights]
  H --> A
```

## Run in GitHub Codespaces

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python -m neuralcore.benchmark
python -m neuralcore.server --host 0.0.0.0 --port 8000
```

Open the forwarded port 8000 in the **Ports** tab; keep port visibility private. The dashboard submits jobs, tracks epoch metrics, compares optimizers, shows confusion matrices, and allows cancellation. Jobs and results persist in SQLite and .runtime/; completed weights are NumPy archives. Stop the server with Ctrl+C.

## Recorded benchmark

The three shallow optimizer runs ran for 40 epochs with the same seed, hidden width 64, batch size 64, L2=0.0001. Learning rates differ as explicit experimental configurations.

| Optimizer | Learning rate | Test accuracy |
|---|---:|---:|
| Majority baseline | — | 10.00% |
| SGD | .05 | 93.33% |
| Momentum | .03 | 96.11% |
| Adam | .01 | 97.50% |
| Deep Adam (3 hidden layers) | .01 | 97.22% |

Train/validation/test: 1,077 / 360 / 360 examples. Each optimizer selects its best checkpoint using validation cross-entropy, then scores the held-out split. The deep model is also numerically checked across 103 coordinates, with maximum scaled error 2.6351913706701424e-11. The finite-difference gradient audit covers all 43 parameters of a small network and measured maximum scaled error 4.86e-11.

These are real CPU training runs, not simulated metrics. The held-out comparison is exploratory; repeated dashboard experiments can expose the test set and should not be used to tune a claimed final model. A separate untouched evaluation set would be needed for an unbiased final estimate.

## Implementation

- model.py: explicit dense layers (one to four hidden layers), ReLU, stable softmax cross-entropy, backpropagation, SGD, momentum and Adam.
- train.py: stratified splits, mini-batch training, checkpoint selection, F1 and confusion matrices.
- benchmark.py: automated comparison with majority baseline and numerical gradient audit.
- jobs.py: bounded persistent queue, cancellation and restart recovery.
- server.py: local JSON API and dashboard serving.
- web/index.html: responsive dashboard with live polling and canvas charts.
- results/: actual benchmark summaries, histories, weights and test log.
- tests/: numerical, training, queue and HTTP integration tests.

## Limitations and deployment

This is a configurable one-to-four-hidden-layer MLP (not a modern large deep network), built to demonstrate the foundations of deep learning. It does not compare against a third-party neural framework. The job server is a local single-user prototype: no authentication, TLS, quotas beyond active queue size, distributed workers, or production observability. Do not expose it as a public internet service. Docker and GitHub Actions configurations are included but not executed locally. See technical documentation for mathematics, API contract, and engineering tradeoffs.
