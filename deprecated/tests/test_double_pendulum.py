"""Historical double-pendulum tracking example with a 75-step iLQR plan."""

import time

import jax.numpy as jnp
import numpy as np
import tigercontrol
from tigercontrol.controllers.ilqr import ILQR


def test_double_pendulum(verbose=False):
    # Retain the experiment's synthetic tracking objective.
    def cost(x, u):
        return (x[0] - x[2]) ** 2

    env = tigercontrol.environment("DoublePendulum", loss=cost)
    controller = ILQR(env, max_iterations=25, lamb=0.1, threshold=0.01)
    horizon = 75
    try:
        for _ in range(10):
            x = env.reset()
            actions = controller.plan(x, horizon)
            assert actions.shape == (horizon, 1)
            assert np.isfinite(actions).all()
            np.testing.assert_array_equal(env.get_state(), x)
            for action in actions:
                if verbose:
                    env.render()
                    time.sleep(1 / 15)
                predicted = env.get_dynamics()(x, action)
                x, reward, done, _ = env.step(action)
                np.testing.assert_allclose(x, predicted, atol=1e-6)
                assert np.isfinite(x).all() and np.isfinite(reward)
                assert abs(x[0]) <= jnp.pi and abs(x[1]) <= jnp.pi
                if done:
                    break
    finally:
        env.close()


if __name__ == "__main__":
    test_double_pendulum(verbose=True)
