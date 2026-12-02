# Subspace Guard (`subspace-guard`)

Hardware-agnostic **Pre-Hilbert Subspace Defect** middleware for frozen open-weight LLMs (`Qwen2.5`, `Llama`, `Gemma`, `Mistral`). Provides pre-decode hallucination abstention and zero-forgetting continual domain expansion without gradient updates or custom CUDA kernels.

## Key Features
- **Frozen ID Mean-Centering:** Removes LLM layer `-4` representation anisotropy before L2 normalization.
- **Coherence-Bounded Dictionary (`mu_gate = 0.85`):** Compresses domain representations (4.2× smaller than store-all k-NN) with LRU eviction.
- **Fixed 16×16 Local Ridge Solver:** Computes subspace residual defect `delta_t` in ~0.12 ms/prompt on CPU.
- **Portable Epistemic Dictionaries (`.pt`):** Save and swap lightweight domain perimeters onto any frozen backbone.
- **Hardware-Agnostic:** Built strictly on standard PyTorch primitives—runs natively on CPU, AMD ROCm, Apple Metal, and CUDA.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quickstart

```bash
python examples/quickstart.py
```

## Benchmark

```bash
python examples/benchmark_stress.py
```
