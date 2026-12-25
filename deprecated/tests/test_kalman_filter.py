"""Recover a constant scalar signal from independent noisy measurements."""

import jax.random as random
import numpy as np

from tigercontrol.utils.filters.kalman_filter import KalmanFilter


def test_kalman_filter(steps=100, show_plot=False):
    x_true, sigma = 1.0, 0.3
    # R is a variance, while Gaussian samples are scaled by standard deviation.
    controller = KalmanFilter(x=0, A=1, B=0, H=1, P=1, Q=0, R=sigma**2)
    observations = x_true + sigma * random.normal(random.PRNGKey(42), (steps,))
    estimates = [float(controller.step(0, z)[0, 0]) for z in observations]
    # Closed-form Gaussian posterior for a N(0, 1) prior on a constant.
    expected = np.cumsum(np.asarray(observations, dtype=float)) / (np.arange(1, steps + 1) + sigma**2)
    np.testing.assert_allclose(estimates, expected, atol=1e-6)
    np.testing.assert_allclose(controller.P, sigma**2 / (steps + sigma**2), rtol=1e-6)

    if show_plot:
        import matplotlib.pyplot as plt
        plt.plot((x_true - np.array(estimates))**2)
        plt.title("Kalman filter squared error on a constant signal")
        plt.show()


if __name__ == "__main__":
    test_kalman_filter(show_plot=True)
