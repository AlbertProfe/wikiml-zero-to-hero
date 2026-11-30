# wikiml-zero-to-hero

Lab code that accompanies the **Deep Learning** labs on [ml.albertprofe.dev](https://ml.albertprofe.dev), following Andrej Karpathy’s course [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

The first folder, `01-micrograd/`, is a step-by-step walkthrough of lecture 1: a tiny autograd engine and a small multi-layer perceptron, trained on four examples in pure Python.

## Credit

This work is derived from, and would not exist without:

- Andrej Karpathy, *Neural Networks: Zero to Hero*, 2022 — [playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- Lecture 1, *The spelled-out intro to neural networks and backpropagation: building micrograd* — [video](https://www.youtube.com/watch?v=VMj-3S1tku0)
- [karpathy/micrograd](https://github.com/karpathy/micrograd), released under the MIT Licence

The code in `01-micrograd/` follows the lecture’s `Value`, `Neuron`, `Layer` and `MLP` design. We have added comments and a small training script for the classroom. Please credit Karpathy if you reuse it.

## Licence

MIT. See [LICENSE](LICENSE). The original micrograd licence notice is preserved there.

## Layout

```
01-micrograd/    lecture 1 — autograd engine, a tiny MLP, and a training demo
```

Run the micrograd demo with:

```bash
cd 01-micrograd
python train.py
```

There is no dependency beyond Python 3. Tags such as `z2h-01` pin the version that the wiki pages link to.
