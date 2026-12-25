"""Noisy scalar LQR with state feedback."""

import jax.numpy as jnp
import numpy as np
import tigercontrol


def get_trajectory(environment, controller, T=100):
    environment_id, environment_params = environment
    controller_id, controller_params = controller
    env = tigercontrol.environment(environment_id, **environment_params)
    x = env.reset()
    policy = tigercontrol.controller(controller_id)(env.A, env.B, **controller_params)
    trajectory, norms, averages = [], [], []
    total = 0.0
    for i in range(T):
        # Feed back the measured state, including the previous disturbance.
        u = policy.get_action(x)
        x = env.step(u)
        trajectory.append(x)
        norms.append(jnp.linalg.norm(x))
        total += norms[-1] + jnp.linalg.norm(u)
        averages.append(total / (i + 1))
    return trajectory, norms, averages


def test_lqr(steps=10, show_plot=False):
    one = jnp.eye(1)
    environment = ("LDS", dict(
        n=1, m=1, noise_magnitude=0.2, noise_distribution="normal",
        system_params={"A": one, "B": one}, initial_state=jnp.ones(1),
    ))
    controller = ("LQR", {"Q": one, "R": one})
    states, norms, averages = get_trajectory(environment, controller, T=steps)
    assert np.shape(states) == (steps, 1) and np.isfinite(states).all()
    # For A = B = Q = R = 1 the stationary gain is (sqrt(5) - 1)/2.
    gain = (np.sqrt(5) - 1) / 2
    expected_actions = gain * np.r_[1, np.asarray(norms)[:-1]]
    expected = np.cumsum(np.asarray(norms) + expected_actions) / np.arange(1, steps + 1)
    np.testing.assert_allclose(averages, expected, rtol=1e-6)
    if show_plot:
        import matplotlib.pyplot as plt
        plt.plot(norms, label="LQR")
        plt.title("LQR on a noisy LDS")
        plt.show()


if __name__ == "__main__":
    test_lqr(show_plot=True)
