"""Independent numerical checks for the control book and paper recurrences."""

import jax.numpy as jnp
import numpy as np
import pytest

from tigercontrol import set_key
from tigercontrol.controllers import BPC, GPC, LQR
from tigercontrol.controllers.gpc_v2 import GPC_v2
from tigercontrol.environments import CartPole, LDS, Pendulum
from tigercontrol.planners import planner


def test_lqr_riccati_gain_and_plan():
    # Hazan, ch. 5. Solve the scalar Riccati quadratic directly rather
    # than calling the same numerical DARE solver as the implementation.
    a, b, q, r = 1.1, .7, 5., 2.
    p = max(np.roots([b**2, r * (1 - a**2) - q * b**2, -q * r]))
    gain = a * b * p / (r + b**2 * p)
    ctrl = LQR([[a]], [[b]], [[q]], [[r]])
    np.testing.assert_allclose(ctrl.K, [[gain]], rtol=1e-6)
    assert abs(a - b * gain) < 1
    expected = -gain * 2 * (a - b * gain)**np.arange(5)
    np.testing.assert_allclose(np.asarray(ctrl.plan([2.], 5))[:, 0], expected, rtol=2e-6)
    assert ctrl.get_action(jnp.ones((1, 1))).shape == (1, 1)


@pytest.mark.parametrize('history,elapsed', [(1, 1), (3, 2), (3, 5)])
def test_gpc_matches_finite_difference_of_replayed_policy(history, elapsed):
    # Agarwal et al. (2019), Algorithm 1. The rollout length HH need
    # not equal the controller memory H. Exercise startup and truncation.
    a, b, k, x0 = .85, .75, .2, .4
    noise = np.array([.3, -.5, .75, -.1, -.35])
    M = np.array([.13, -.22])
    ctrl = GPC([[a]], [[b]], Q=jnp.array([[2.]]), R=jnp.array([[3.]]),
               K=[[k]], H=2, HH=history, lr=.1)
    ctrl.M = M[:, None, None]
    x = x0
    for t in range(elapsed + 1):
        u = ctrl.get_action(jnp.array([x]))
        if t == 0:
            np.testing.assert_array_equal(ctrl.w, 0.)
        if t < elapsed:
            x = a * x + b * float(u[0]) + noise[t]
    np.testing.assert_allclose(ctrl.w[-elapsed:, 0, 0], noise[:elapsed], atol=1e-6)

    def cost(coeff):
        state = x0 if elapsed <= history else 0.
        for t in range(max(0, elapsed - history), elapsed + 1):
            window = np.array([noise[i] if i >= 0 else 0. for i in (t-2, t-1)])
            action = -k * state + coeff @ window
            if t < elapsed:
                state = a * state + b * action + noise[t]
        return 2 * state**2 + 3 * action**2

    diff = [(cost(M + e) - cost(M - e)) / 2e-5 for e in 1e-5 * np.eye(2)]
    ctrl.update(cost(M))
    np.testing.assert_allclose(ctrl.M[:, 0, 0], M - .1 * np.array(diff), atol=1e-6)


def test_gpc_cost_override_projection_and_direct_gradient():
    ctrl = GPC([[.5]], [[1.]], K=[[0.]], H=1, HH=1, lr=.1, radius=.25)
    ctrl.get_action(jnp.zeros((1, 1)))
    ctrl.get_action(jnp.ones((1, 1)))
    ctrl.update(cost=lambda x, u: jnp.sum(10 * u))
    np.testing.assert_allclose(ctrl.M, -.25)
    ctrl.update(grad=-jnp.ones_like(ctrl.M))
    np.testing.assert_allclose(ctrl.M, -.15)


def test_environment_gpc_history_and_loss():
    env = LDS(1, 1, system_params={'A': [[.8]], 'B': [[.5]]})
    ctrl = GPC_v2(env, H=1, look_back=1, K=[[.2]], lr=.1,
                  cost_fn=lambda x, u: jnp.sum(2 * u))
    ctrl.update_history(jnp.array([2.]))
    ctrl.update_history(jnp.array([1.9]))  # 1.9 - (.8*2 + .5*(-.4)) = .5
    np.testing.assert_allclose(ctrl.w[-1], .5)
    ctrl.update_params()
    np.testing.assert_allclose(ctrl.params, -.1)
    np.testing.assert_allclose(ctrl.get_action(jnp.array([1.])), [-.25])


def test_bpc_gradients_are_scaled_and_delayed():
    # Gradu et al. (2020), Algorithm 2. HH=2 means the first nonzero
    # estimate g_2 is used after observing cost_3, not before.
    set_key(7)
    ctrl = BPC([[.8]], [[1.]], H=2, lr=.015, delta=.2,
               project=False, include_bias=False, K=[[0.]])
    for t in range(4):
        action = ctrl.get_action(jnp.array([1.]))
        assert action.shape == (1,)
        np.testing.assert_allclose(np.linalg.norm(ctrl.eps[-1]), 1., atol=1e-6)
        if t == 2:
            g2 = (2 / .2) * 3 * np.sum(ctrl.eps, axis=0)
        ctrl.update(float(t + 1))
        if t < 3:
            np.testing.assert_array_equal(ctrl.M, 0.)
    np.testing.assert_allclose(ctrl.M, -.015 / 4**.75 * g2, atol=1e-6)
    np.testing.assert_array_equal(ctrl.bias, 0.)


def test_bpc_joint_bias_projection():
    set_key(5)
    ctrl = BPC([[1.]], [[1.]], H=1, lr=1., delta=.1)
    for _ in range(2):
        ctrl.get_action(jnp.zeros((1, 1)))
        direction = np.r_[ctrl.eps[-1].ravel(), ctrl.eps_bias[-1].ravel()]
        np.testing.assert_allclose(np.linalg.norm(direction), 1., atol=1e-6)
        ctrl.update(100.)
    np.testing.assert_allclose(np.r_[ctrl.M.ravel(), ctrl.bias.ravel()], -.9 * direction,
                               atol=1e-6)


def test_ilqr_matches_finite_horizon_riccati_with_loss_override():
    # Nonzero initial condition distinct from the environment's own state.
    a, b, q, r, start, T = .85, .4, 2.5, .2, 1.3, 7
    env = LDS(1, 1, system_params={'A': [[a]], 'B': [[b]]}, initial_state=[-5.])
    env.reset()
    model = planner('ILQR')(env, max_iterations=1, lamb=0.,
                            loss=lambda x, u: q * x @ x + r * u @ u)
    # A single undamped step solves the linear quadratic problem exactly.
    p, gains = 0., []
    for _ in range(T):
        gain = b * p * a / (r + b**2 * p)
        gains.append(gain)
        p = q + a * p * (a - b * gain)
    x, expected = start, []
    for gain in reversed(gains):
        expected.append(-gain * x)
        x = a * x + b * expected[-1]
    actual = model.plan([[start]], T)
    assert actual.shape == (T, 1)
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(env.get_state(), [-5.])
    # Also exercise the stateful controller through the final time index.
    policy = model.OpenLoopController(actual, jnp.zeros((T, 1)),
                                      jnp.zeros((T, 1, 1)), jnp.zeros_like(actual))
    data = model.rollout(policy, T, True, True, True, x_0=[start])
    np.testing.assert_allclose(data['u'], actual)
    np.testing.assert_allclose(data['dynamics_grad'][0], [[a, b]])
    np.testing.assert_allclose(data['loss_hessian'][0], np.diag([2*q, 2*r]))


@pytest.mark.parametrize('env_class,x0', [(CartPole, [0., .01, .08, 0.]),
                                         (Pendulum, [.2, .0])])
def test_ilqr_improves_nonlinear_stage_cost_without_stepping_env(env_class, x0):
    env = env_class()
    previous = env.reset()
    model = planner('ILQR')(env, max_iterations=5, lamb=.01)
    actions = model.plan(jnp.asarray(x0), 12)

    def cost(us):
        x, total = jnp.asarray(x0), 0.
        for u in us:
            total += float(env.get_loss()(x, u))
            x = env.get_dynamics()(x, u)
        return total

    assert cost(actions) < cost(jnp.zeros_like(actions))
    np.testing.assert_array_equal(previous, env.get_state())
