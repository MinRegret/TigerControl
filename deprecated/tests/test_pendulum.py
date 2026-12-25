"""Ten episodes of the unforced pendulum."""

import time

import jax.numpy as jnp
import numpy as np
import tigercontrol


def test_pendulum(verbose=False):
    env = tigercontrol.environment("Pendulum")
    try:
        for _ in range(10):
            observation = env.reset()
            for _ in range(50):
                if verbose:
                    env.render()
                    time.sleep(1 / 30)
                theta, speed = observation
                observation, cost, done = env.step(jnp.zeros(1))
                np.testing.assert_allclose(cost, theta**2, atol=2e-5)
                # Independent forward Euler reference for a unit rod.
                expected = np.clip(speed + env.dt * 1.5 * env.g * np.sin(theta),
                                   -env.max_speed, env.max_speed)
                np.testing.assert_allclose(observation[1], expected, atol=2e-6)
                assert -jnp.pi <= observation[0] <= jnp.pi and not done
    finally:
        env.close()


if __name__ == "__main__":
    test_pendulum(verbose=True)
