"""DynaBoost 1, from Agarwal et al. (2020), Algorithm 1."""

import jax.numpy as jnp
import numpy as np
import pytest

import tigercontrol
from tigercontrol.controllers import DynaBoost
from tigercontrol.controllers.gpc_v2 import GPC_v2
from tigercontrol.environments import LDS


def test_dynaboost():
    # Two weak learners, one disturbance coefficient each. Their distinct
    # predictions make the order of the partial mixtures observable.
    env = LDS(1, 1, system_params={'A': [[.5]], 'B': [[1.]]})
    boost = tigercontrol.controller('DynaBoost')(
        env, 'GPC', {'H': 1, 'lr': .01}, N=2, H=2,
        cost_fn=lambda x, u: jnp.sum(x**2 + 3 * u**2))
    first, second = boost.controllers
    first.params = jnp.array([[[.2]]])
    second.params = jnp.array([[[.5]]])
    # x0=0, w0=1, w1=2. The last transition includes the actual
    # ensemble action .4, not either individual learner's action.
    np.testing.assert_allclose(boost.get_action(jnp.array([0.])), [0.])
    np.testing.assert_allclose(boost.get_action(jnp.array([1.])), [.4])
    np.testing.assert_allclose(boost.get_action(jnp.array([2.9])), [.8])
    np.testing.assert_allclose(boost.w[-2:, 0, 0], [1., 2.])
    np.testing.assert_allclose(boost.past_partial_actions[:, :, 0, 0],
                               [[0., 0.], [.2, .4], [.4, .8]])
    # The gradient at prefix zero is (4, 0), at prefix one (4.4, 2.4).
    # The weak policy's Jacobian across these two times is (1, 2).
    boost.update()
    np.testing.assert_allclose(first.params, .2 - .01 * 4)
    np.testing.assert_allclose(second.params, .5 - .01 * (4.4 + 2 * 2.4))


@pytest.mark.parametrize('weak, radius', [('GPC', None), ('GPC_v2', .25), (GPC_v2, 2.)])
def test_weak_projection_uses_stacked_memory(weak, radius):
    env = LDS(1, 1, system_params={'A': [[0.]], 'B': [[1.]]})
    # The learner has two lags even though each linear loss uses one action.
    options = {'H': 2, 'lr': 1., 'radius': radius}
    boost = DynaBoost(env, weak, options, N=2, H=1)
    for x in (0., 3., 4.):
        boost.get_action(jnp.array([x]))
    boost.update(lambda x, u: jnp.sum(10 * u))
    # At both prefixes the unprojected step is (-30, -40).
    bound = 1 / np.sqrt(2) if radius is None else radius
    for learner in boost.controllers:
        np.testing.assert_allclose(learner.params[:, 0, 0],
                                   bound * np.array([-.6, -.8]), atol=1e-6)
    assert options['radius'] == radius


@pytest.mark.parametrize('radius', [0., -1., np.inf, np.nan])
def test_invalid_weak_radius(radius):
    env = LDS(1, 1, system_params={'A': [[0.]], 'B': [[1.]]})
    with pytest.raises(ValueError, match='radius'):
        DynaBoost(env, 'GPC', {'radius': radius})


def test_constant_disturbance_on_stable_plant():
    # x_{t+1} = u_t + 1, K = 0. With no projection the first learner
    # accumulates a constant gradient and the second diverges quadratically.
    env = LDS(1, 1, system_params={'A': [[0.]], 'B': [[1.]]})
    boost = DynaBoost(env, 'GPC', {'H': 2, 'lr': .01}, N=2, H=2)
    x = jnp.zeros(1)
    for _ in range(101):
        u = boost.get_action(x)
        # Unit disturbances imply |u| <= 1, hence |x| <= 2.
        assert abs(float(u[0])) <= 1.00001
        assert abs(float(x[0])) <= 2.00001
        boost.update()
        x = u + 1.
    for learner in boost.controllers:
        assert np.linalg.norm(learner.params) <= 1 / np.sqrt(2) + 1e-6
