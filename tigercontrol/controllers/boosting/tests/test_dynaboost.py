"""DynaBoost 1, from Agarwal et al. (2020), Algorithm 1."""

import jax.numpy as jnp
import numpy as np

import tigercontrol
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
