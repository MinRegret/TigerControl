"""Compare quadratic costs on a double integrator with sinusoidal noise."""

import argparse

import jax.numpy as jnp
import numpy as np

from tigercontrol.controllers.core import quad_loss as quad
from tigercontrol.controllers.gpc import GPC
from tigercontrol.controllers.lqr import LQR


class Wgen:
    def __init__(self, n, m, T=500):
        self.t = 0
        phases = jnp.arange(T * m).reshape(T, m) / (32 * jnp.pi)
        self.w = (jnp.sin(phases) @ jnp.ones((m, n))).reshape(T, n, 1)

    def next(self):
        if self.t >= len(self.w):
            raise StopIteration
        self.t += 1
        return self.w[self.t - 1]


def evaluate(controller, A, B, noise, cost_fn):
    x = jnp.zeros_like(noise.w[0])
    loss = []
    for _ in range(len(noise.w)):
        u = controller.get_action(x)
        cost = cost_fn(x, u)
        loss.append(cost)
        controller.update(cost)
        x = A @ x + B @ u + noise.next()
    loss = jnp.stack(loss)
    return loss, jnp.cumsum(loss) / jnp.arange(1, len(loss) + 1)


def experiment(controllers, T=500, rep=3):
    """Return per-trial costs and running averages under identical disturbances."""
    if T < 1 or rep < 1:
        raise ValueError("Horizon and repetition count must be positive")
    A = jnp.array([[1.0, 1.0], [0.0, 1.0]])
    B = jnp.array([[0.0], [1.0]])
    results = {}
    for cls in controllers:
        trials = [evaluate(cls(A, B), A, B, Wgen(2, 1, T), quad) for _ in range(rep)]
        results[cls.__name__] = np.asarray(trials)
    return results


def test_gpc_lqr():
    results = experiment((LQR, GPC), T=48, rep=1)
    for trial in results.values():
        loss, running = trial[0]
        assert loss.shape == (48,)
        assert np.isfinite(loss).all() and (loss >= 0).all()
        np.testing.assert_allclose(running[-1], np.mean(loss), rtol=1e-6)
        # x_0 = w_0 = 0, so the first two costs are zero. The first
        # nonzero control is based on x_2 = w_1 and the same LQR gain.
        np.testing.assert_array_equal(loss[:2], 0)
        assert loss[2] > 0
    np.testing.assert_allclose(results["LQR"][0, 0, 2], results["GPC"][0, 0, 2])
    assert not np.allclose(results["GPC"][0, 0], results["LQR"][0, 0])


def main(controllers):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("T", type=int, nargs="?", default=500)
    parser.add_argument("rep", type=int, nargs="?", default=3)
    args = parser.parse_args()
    for name, trials in experiment(controllers, args.T, args.rep).items():
        print(f"{name} average cost = {trials[:, 0].mean():.6f}")


if __name__ == "__main__":
    main((LQR, GPC))
