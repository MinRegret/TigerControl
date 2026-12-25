"""Replay the direct JAX tutorial through the simulator and controller APIs."""

from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import numpy as np

import tigercontrol as tc


def evaluate(name, example):
    env = tc.environment("LDS", n=2, m=1,
                         system_params={"A": example["A"], "B": example["B"]},
                         initial_state=np.zeros(2),
                         noise_distribution=lambda n, x, u, w, t: example["W"][t-1])
    options = {} if name == "LQR" else {"H": example["M"], "HH": example["H"], "lr": example["lr"]}
    controller = tc.controller(name)(env.A, env.B, **options)
    x = env.reset()
    losses = []
    for _ in range(example["T"]):
        u = controller.get_action(x)
        losses.append(x @ x + u @ u)
        controller.update(losses[-1])
        x = env.step(u)
    return np.asarray(losses)


if __name__ == "__main__":
    example = runpy.run_path(str(Path(__file__).with_name("gpc-jax.py")))
    for name, rate in [("LQR", 0.), ("GPC", example["lr"])]:
        losses = evaluate(name, example)
        np.testing.assert_allclose(losses, example["evaluate"](rate), atol=5e-5, rtol=1e-4)
        print(name, losses.mean())
        plt.plot(losses, label=name)
    plt.legend()
    plt.show()
