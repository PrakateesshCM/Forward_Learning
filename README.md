# Fourier-Bound Expert Routing (FBER)

A closed-form, backprop-free neural network. Each layer is fit with ridge
regressions on label-conditioned targets, and layers are stacked greedily.

## How it works

For layer input A and one-hot labels Y:

1. Fixed random projections Q (inputs) and U (labels).
2. Targets Z~ = circular_convolution(tanh(AQ), tanh(YU)), computed with FFTs.
   Y is one-hot, so each class contributes one fixed random vector.
3. K-Means on A gives soft routing pi_k(a) = softmax_k(-gamma * ||a - mu_k||).
4. Per-expert weighted ridge regression: W_k = (A^T D_k A + lambda I)^-1 A^T D_k Z~.
5. Forward pass: h = tanh(sum_k pi_k(a) [a, 1] W_k).
6. The final readout is a plain ridge regression from the last layer to Y.

## What this repo does NOT claim

- Circular-convolution binding with random vectors is only approximately
  orthogonal (crosstalk is about 1/sqrt(m)), not zero. See fber/analysis.py
  and tests/test_fber.py for an empirical measurement.
- No unbinding step is performed. The binding only generates hidden-layer targets.
- Benefit of expert routing is not established. In the benchmark below,
  K=1 (no routing) matches the best K on every dataset.

## Installation

    pip install -r requirements.txt
    pip install -e .

## Usage

    python scripts/train.py        # Iris demo
    python tests/test_fber.py      # or: pytest
    python scripts/benchmark.py    # writes results/*.csv

## Benchmark protocol

7 datasets, 5 seeds, stratified 60/20/20 splits. FBER hyperparameters
(experts in {1,2,3,5}, hidden in {32,64,128}, lambda in {1e-3,1e-2,1e-1}) are
selected on validation accuracy, then retrained on train+val. Baselines use
default hyperparameters. Test accuracy is reported as mean +- std over seeds.
Run scripts/benchmark.py to reproduce; paste your own table here.

## Results from one run (test accuracy, mean over 5 seeds)

| Dataset         | FBER   | FBER K=1 | LogReg | Ridge  | SVM-RBF |
|-----------------|--------|----------|--------|--------|---------|
| Iris            | 0.9533 | 0.9533   | 0.9600 | 0.8600 | 0.9600  |
| Wine            | 0.9778 | 0.9778   | 0.9889 | 0.9778 | 1.0000  |
| Breast Cancer   | 0.9614 | 0.9561   | 0.9825 | 0.9632 | 0.9719  |
| Digits          | 0.9494 | 0.9494   | 0.9700 | 0.9383 | 0.9833  |
| Moons           | 0.9990 | 0.9990   | 0.8720 | 0.8680 | 0.9990  |
| Circles         | 1.0000 | 1.0000   | 0.4620 | 0.4620 | 1.0000  |
| Multimodal      | 0.8370 | 0.8360   | 0.8460 | 0.8480 | 0.8850  |

FBER's nonlinearity (tanh layers) already handles Moons and Circles; routing
did not add measurable accuracy here, and a tuned SVM-RBF is as good or better.
