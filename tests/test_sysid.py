"""Numerical checks for the research system identification experiments."""

import numpy as np
import pytest

from research.controllers.bpc_sysid import BPC_SystemID
from research.controllers.cartpole_regression_sysid import RegressionSystemID as CartPoleID
from research.controllers.lqr_sysid import LQR_SystemID
from research.controllers.pendulum_regression_sysid import RegressionSystemID as PendulumID
from research.controllers.regression_sysid import RegressionSystemID
from research.controllers.system_id import SystemID
from tigercontrol import set_key
from tigercontrol.controllers import LQR


A = np.array([[.75, .2], [-.1, .5]])
B = np.array([[.1], [.8]])
K = np.array([[.12, -.1]])


@pytest.mark.parametrize("estimator", [RegressionSystemID, CartPoleID, PendulumID])
def test_regression_separates_episodes_and_uses_final_transition(estimator):
    set_key(22)
    model = estimator()
    model.initialize(2, 1, K)
    for start in (np.array([[1.], [0.]]), np.array([[10.], [-12.]])):
        x = start
        for _ in range(8):
            u = model.get_action(x)
            assert u.shape == (1, 1)
            x = A @ x + B @ u
        model.get_action(x, done=True)
    model.get_action(np.array([-1., 3.]))
    for _ in range(2):
        a, b = model.system_id()
        np.testing.assert_allclose(a, A, atol=1e-6)
        np.testing.assert_allclose(b, B, atol=1e-6)
        assert len(model.stash) == 2


@pytest.mark.parametrize("blocks", [False, True])
def test_moments_match_explicit_lagged_products(blocks):
    # Compare the overlapping estimator of Algorithm 3 and the disjoint
    # blocks of Ch. 8 with explicit sums, including the BK correction.
    set_key(13)
    model = SystemID()
    model.initialize(2, 1, K=K, k=2, gamma=0.)
    states, signs = [np.array([.1, -.2])], []
    for _ in range(30):
        x = states[-1]
        u = np.asarray(model.get_action(x))
        signs.append(np.sign(u + K @ x))
        states.append(A @ x + B @ u)
        model.update(states[-1])
    starts = range(0, 28, 3 if blocks else 1)
    N = [np.mean([np.outer(states[t+j+1], signs[t]) for t in starts], axis=0)
         for j in range(3)]
    expected_A = np.hstack(N[1:]) @ np.linalg.pinv(np.hstack(N[:-1])) + N[0] @ K
    a, b = model.system_id(blocks=blocks)
    np.testing.assert_allclose(a, expected_A, atol=1e-5)
    np.testing.assert_allclose(b, N[0], atol=1e-6)


def test_explore_then_control():
    set_key(16)
    x = np.array([.25, -.35])
    ctrl = LQR_SystemID()
    Q, R = np.diag([2., 3.]), np.array([[.2]])
    ctrl.initialize(2, 1, x, 16, K, Q, R)
    for _ in range(16):
        u = ctrl.get_action()
        x = A @ x + B @ u
        ctrl.update(0., x)
    np.testing.assert_allclose(ctrl.A, A, atol=1e-6)
    np.testing.assert_allclose(ctrl.B, B, atol=1e-6)
    np.testing.assert_allclose(ctrl.K, LQR(A, B, Q, R).K, atol=1e-6)
    np.testing.assert_allclose(ctrl.get_action(), -ctrl.K @ x, atol=1e-6)


def test_bandit_learning_starts_after_identification():
    set_key(21)
    ctrl = BPC_SystemID()
    x = np.array([.4, -.2])
    ctrl.initialize(2, 1, 2, K, 20, .1, x, initial_lr=.001)
    for _ in range(20):
        u = ctrl.get_action()
        x = A @ x + B @ u
        ctrl.update(1., x)
    assert ctrl.bpc.t == 0
    np.testing.assert_allclose(ctrl.w_past[-1], x)
    np.testing.assert_allclose(ctrl.bpc.K, K)
    for _ in range(6):
        u = ctrl.get_action()
        x = A @ x + B @ u
        ctrl.update(1., x)
    assert ctrl.bpc.t == 6
    assert 0 < np.linalg.norm(ctrl.M) <= .901


def test_regression_does_not_amplify_roundoff_in_unobserved_direction():
    set_key(33)
    model = RegressionSystemID()
    model.initialize(2, 1)
    # Duplicate sensor channels differ only at float32 precision.
    for t in range(20):
        value = np.sin(t)
        model.get_action(np.array([value, value + 1.e-7 * np.cos(t)], dtype=np.float32))
    a, b = model.system_id()
    assert np.linalg.norm(a) < 2 and np.linalg.norm(b) < 2
    np.testing.assert_allclose(a[:, 0], a[:, 1], atol=1e-6)
