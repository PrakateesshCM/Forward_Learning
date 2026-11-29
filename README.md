# Fourier-Bound Expert Routing (FBER)

A fully feedback-free, single-pass neural network architecture that eliminates representational crosstalk and multimodal underfitting.

## Mathematical Core
FBER combines two paradigms:
1. **Holographic Binding (Hyper-FP):** Uses Fast Fourier Transforms (FFT) to bind inputs and labels via circular convolution, mathematically guaranteeing zero crosstalk.
2. **Mixture-of-Experts (MoE-FP):** Uses a closed-form K-Means router to partition data into K localized subspaces, solving a weighted Ridge Regression for each expert.

## Installation
```bash
pip install -r requirements.txt
pip install -e .