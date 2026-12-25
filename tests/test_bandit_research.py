"""Numerical regressions for the historical bandit-control examples."""

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from research.bandit_sanity_check import run
from research.bpc_cartpole import CartPole
from research.bpc_pendulum import Pendulum
from research.controllers.bandit_memory import BanditMemory
from tigercontrol.utils import set_key


def test_memory_estimate_delay_and_perturbed_history():
    set_key(11)
    memory = BanditMemory(jnp.zeros((3, 2)), 2, 3, delta=.2, initial_lr=.02)
    directions = np.asarray(memory.u)
    assert_allclose(np.linalg.norm(directions, axis=1), 1., atol=1e-6)
    x, played, loss = memory.step(lambda window: 1.)
    assert_allclose(x, 0.)
    assert_allclose(played, .2 * directions[-1])
    assert_allclose((memory.x + .2 * memory.u)[-2], played)
    assert_allclose(memory.step(lambda window: 0.)[0], 0.)
    # The first full loss occurs at t=3, and enters the update at t=5.
    estimate = (2 / .2) * loss * directions.sum(axis=0)
    x, _, _ = memory.step(lambda window: 0.)
    assert_allclose(x, -.02 / 5**.75 * estimate, atol=1e-7)


def test_memory_projection_one_round_and_reproducible_sanity_run():
    memory = BanditMemory(jnp.array([[100., -2.]]), 2, 1, delta=.2, magnitude=1., f=lambda w: 50.)
    for _ in range(5):
        center, played, _ = memory.step()
        assert np.linalg.norm(center) <= .8 + 1e-6
        assert np.linalg.norm(played) <= 1. + 1e-6
    losses = run(T=15, d=2, H=3)
    assert losses.shape == (15,) and np.isfinite(losses).all()
    assert_allclose(losses, run(T=15, d=2, H=3))


def test_research_column_state_and_linearizations():
    set_key(4)
    for model in (CartPole, Pendulum):
        env = model()
        x = env.reset()
        u = jnp.array([[.1]])
        A, B = env.get_dynamics(x, u)
        assert A.shape == (env.n, env.n) and B.shape == (env.n, 1)
        expected = env.get_dynamics()(x, u)
        state = env.step(u)
        if isinstance(state, tuple):
            state, done = state
            assert not done
        assert state.shape == (env.n, 1)
        assert_allclose(state[:, 0], expected)
    # The research pendulum has a 3 N m limit, unlike the 1 N m default.
    assert_allclose(env.get_dynamics()(jnp.zeros(2), 4.), [0., .45], atol=1e-6)
