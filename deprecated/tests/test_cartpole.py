"""Historical ten-episode CartPole iLQR experiment."""

import time

import jax.numpy as jnp
import numpy as np
import tigercontrol
from tigercontrol.controllers.ilqr import ILQR


def test_cartpole(verbose=False):
    env = tigercontrol.environment("CartPole")
    Q = jnp.diag(jnp.array([0.1, 0.0, 1.0, 0.0]))

    def cost(x, u):
        return x @ Q @ x + 0.1 * (u @ u)

    controller = ILQR(env, max_iterations=25, lamb=0.1, threshold=0.01, loss=cost)
    horizon = 75
    zero = jnp.zeros(1)
    try:
        for _ in range(10):
            x = baseline = env.reset()
            actions = controller.plan(x, horizon)
            assert actions.shape == (horizon, 1)
            np.testing.assert_array_equal(env.get_state(), x)
            planned_cost = zero_cost = 0.0
            for action in actions:
                if verbose:
                    env.render()
                    time.sleep(1 / 50)
                planned_cost += float(cost(x, action))
                zero_cost += float(cost(baseline, zero))
                x = env.step(action)
                baseline = env.get_dynamics()(baseline, zero)
            assert np.isfinite(x).all()
            assert planned_cost <= zero_cost + 1e-5 * max(1, zero_cost)
    finally:
        env.close()


if __name__ == "__main__":
    test_cartpole(verbose=True)
