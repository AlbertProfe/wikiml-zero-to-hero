# 01 — micrograd

A small autograd engine and a multi-layer perceptron, written as a classroom walkthrough of Andrej Karpathy’s lecture *The spelled-out intro to neural networks and backpropagation: building micrograd*.

**Credit.** The design and the core implementation follow [karpathy/micrograd](https://github.com/karpathy/micrograd) (MIT Licence, Copyright (c) 2022 Andrej Karpathy). The lecture is the first video in [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ). Please keep this credit if you reuse the code.

**Licence.** MIT — see the [LICENSE](../LICENSE) at the repository root.

## Files

- `engine.py` — the `Value` class: data, gradient, the local `_backward`, and `backward()` with a topological sort.
- `nn.py` — `Neuron`, `Layer`, and `MLP`, with `parameters()` and `zero_grad()`.
- `train.py` — a training loop on Karpathy’s four-example toy dataset (pure Python, no PyTorch).

```bash
python train.py
```

The same ideas are unpacked, with live cells, in the wiki labs Lab#DL-0001 to Lab#DL-0004.
