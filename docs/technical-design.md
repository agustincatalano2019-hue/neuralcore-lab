# Technical design and mathematical derivation

## Network
Input X has shape (B,64), W1 has shape (64,H), b1 shape (H,), W2 shape (H,10), b2 shape (10,).
Z1=XW1+b1; H1=max(0,Z1); Z2=H1W2+b2.
Softmax subtracts the row maximum before exponentiation for numerical stability. Cross entropy is computed from shifted logits and log-sum-exp rather than log of potentially underflowed probabilities.

Objective J = -mean(log p[y]) + λ/2 (||W1||² + ||W2||²).
Output derivative D2=(P-onehot(y))/B.
dW2=H1ᵀD2+λW2; db2=sum rows(D2).
D1=(D2W2ᵀ)⊙1[Z1>0].
dW1=XᵀD1+λW1; db1=sum rows(D1).
This is chain-rule differentiation through two affine layers and a piecewise-linear nonlinearity. ReLU derivative at zero is set to zero.

The configurable deep model repeats affine-ReLU blocks for one to four hidden layers and applies the same reverse recurrence through each layer. Its independent numerical gradient check covers a three-hidden-layer miniature network.

## Optimization
SGD: θ←θ−ηg.
Momentum: m←0.9m+g; θ←θ−ηm.
Adam: m←0.9m+0.1g; v←0.999v+0.001g²; bias-correct both states; θ←θ−ηmhat/(sqrt(vhat)+1e−8).
He-style initialization scales Gaussian weights by sqrt(2/fan_in).
Numerical gradient check uses central differences at epsilon=1e−5 for each coordinate of a small network, comparing scaled absolute error with analytic derivatives.

## Data and experiment design
The bundled sklearn digits dataset has 1,797 samples. Inputs are normalized by known pixel scale 16. Stratified split uses 20% test and 25% validation from the remaining 80%, so roughly 60/20/20. Seed controls split, initialization, and batch shuffle. Each training epoch evaluates validation cross-entropy; the minimum-validation-loss checkpoint is restored before final scoring. Confusion matrix uses fixed class labels 0–9 and macro F1 averages classes equally.

The recorded runs are a controlled optimizer comparison at specified learning rates, not a hyperparameter-tuned optimizer competition. The test split is common when seed is common; changing seed changes both training and split, so results are not directly paired. Test values shown in the dashboard are exploratory. A production evaluation protocol should lock the split and hide test metrics until model selection completes.

## Automation and lifecycle
POST /api/jobs accepts a JSON Config object with bounded fields, validates it, and persists a queued job. A single worker claims oldest queued work, emits epoch progress and writes weights and metrics. Status transitions: queued → running → completed/failed/cancelled; queued may be cancelled before pickup. Cancellation is cooperative at epoch boundaries; a worker interrupted after the final boundary may still write files, but cannot mark cancelled work completed. On restart, in-flight jobs are marked failed; queued jobs remain available. SQLite state is local, intended for a single server process. The queue limits active jobs to five. Old results are not automatically deleted.

GET /api/jobs lists up to 30 recent jobs; GET /api/jobs/{id} reads one; POST /api/jobs/{id}/cancel requests cancellation; GET /api/benchmark returns committed reference results. Requests are limited to 4 KiB JSON bodies. The dashboard polls once per second and plots loss curves and final confusion matrices. HTML uses textContent for untrusted text.

## Verification and boundaries
Regression tests validate gradient agreement, numerical stability, optimizer direction, config bounds, dataset size, reproducibility, learning performance, cancellation, persistence of weights, HTTP integration and invalid requests. Tests exercise live localhost HTTP. No independent browser rendering test or external load testing was performed. No public authentication is provided: restrict to a private Codespaces port. For production introduce authorization, rate limiting, database migrations, worker leases, task idempotency, quotas, artifact storage and monitoring. For more advanced architectures implement dropout and batch normalization, then verify gradients against a reference library. For meaningful generalization, use fixed split versioning and a genuinely untouched final dataset.

## Interview discussion
Explain chain rule, the role of cross entropy and stable softmax, why validation is used for checkpointing, how Adam differs from momentum, the distinction between numerical gradient agreement and model accuracy, why repeated test evaluation biases model selection, and how the job queue avoids concurrent claims within a single worker process.
