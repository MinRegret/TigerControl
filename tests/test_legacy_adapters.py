"""Regression checks for the stateful research interfaces."""

import jax.numpy as jnp
import numpy as np
import pytest

from research.controllers.bpc import BPC
from research.controllers.gpc import GPC
from research.controllers.kalman_filter import KalmanFilter
from research.controllers.lqr import LQR
from research.environments.lds import LDS


def test_legacy_kalman_multistep_prediction_does_not_mutate():
    kf = KalmanFilter()
    kf.initialize(jnp.ones(2), jnp.eye(2), jnp.ones((2, 1)), jnp.eye(2),
                  jnp.eye(2), jnp.zeros((2, 2)), jnp.eye(2))
    predicted = kf.predict(1, jnp.zeros(2), n=2)
    np.testing.assert_allclose(predicted, 1.5)
    np.testing.assert_allclose(kf.x, 1.0)
    np.testing.assert_allclose(kf.step(1, jnp.zeros(2), n=2), predicted)


def test_legacy_lds_preserves_matrices_and_named_noise_inputs():
    env = LDS()
    one = jnp.eye(1)
    env.initialize(1, 1, noise_distribution=lambda w, t: w + t,
                   noise_magnitude=0.5, A=2 * one, B=3 * one, initial_state=jnp.ones(1))
    np.testing.assert_allclose(env.step(1), [5.5])
    np.testing.assert_allclose(env.step(1), [15.5])
    env.reset()
    np.testing.assert_allclose(env.step(1), [5.5])


def test_legacy_lqr_uses_updated_observation():
    agent = LQR()
    one = jnp.eye(1)
    agent.initialize(one, one, 1, 1, x=jnp.ones(1))
    gain = (np.sqrt(5) - 1) / 2
    np.testing.assert_allclose(agent.get_action(), -gain)
    agent.update(0, jnp.array([-2.0]))
    np.testing.assert_allclose(agent.get_action(), 2 * gain)


@pytest.mark.parametrize("cls", [GPC, BPC])
def test_legacy_disturbance_controllers(cls):
    A, B = 0.5 * jnp.eye(2), jnp.ones((2, 1))
    x = jnp.array([1.0, 0.0])
    K = jnp.array([[0.2, 0.1]])
    agent = cls()
    if cls is GPC:
        agent.initialize(A, B, H=2, HH=5, K=K, x=x,
                         loss_fn=lambda y, u: y @ y + u @ u)
        bound = 0.1
    else:
        agent.initialize(A, B, 2, 1, 2, K, 0.05, x, initial_lr=0.001)
        bound = 0.95
    initial = agent.M
    for t in range(8):
        u = agent.get_action()
        assert u.shape == (1,)
        np.testing.assert_array_equal(agent.get_action(), u)
        if t == 0:
            np.testing.assert_allclose(u, -K @ x)
        disturbance = jnp.array([0.03 * t, -0.1])
        next_x = A @ x + B @ u + disturbance
        agent.update(x @ x + u @ u, next_x)
        np.testing.assert_allclose(agent.w_past[-1], disturbance, atol=1e-6)
        assert np.linalg.norm(agent.M) <= bound + 1e-6
        x = next_x
    assert agent.T == 9 and not np.allclose(agent.M, initial)
