"""Train a tiny MLP on the four-example dataset from Karpathy's lecture 1.

Derived from the training loop in Andrej Karpathy's lecture
"The spelled-out intro to neural networks and backpropagation: building micrograd"
(https://www.youtube.com/watch?v=VMj-3S1tku0) and from
https://github.com/karpathy/micrograd (MIT Licence,
Copyright (c) 2022 Andrej Karpathy).

Pure Python: no PyTorch, no NumPy. Run from this folder:

    python train.py
"""

import random

from engine import Value
from nn import MLP


def main():
    random.seed(42)

    # Four examples, three inputs each, targets in {-1, +1}.
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    ys = [1.0, -1.0, -1.0, 1.0]

    model = MLP(3, [4, 4, 1])
    print(f"parameters: {len(model.parameters())}")

    steps = 200
    learning_rate = 0.1
    for step in range(steps + 1):
        # forward
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

        # backward (zero the accumulated gradients first)
        model.zero_grad()
        loss.backward()

        # update
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if step % 20 == 0 or step == steps:
            preds = [round(y.data, 3) for y in ypred]
            print(f"step {step:3d}  loss={loss.data:.4f}  preds={preds}")

    print("targets:", ys)


if __name__ == "__main__":
    main()
