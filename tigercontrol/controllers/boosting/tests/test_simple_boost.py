"""Check the single-learner limit of DynaBoost."""

import jax.numpy as jnp
import numpy as np

from tigercontrol.controllers import DynaBoost
from tigercontrol.environments import LDS


def test_single_learner():
    env = LDS(2, 1, system_params={'A': jnp.eye(2), 'B': [[1.], [0.]]})
    boost = DynaBoost(env, 'GPC', {'H': 1, 'lr': .1}, N=1, H=1)
    boost.get_action(jnp.zeros((2, 1)))
    state = jnp.array([[1.], [-2.]])
    boost.update_history(state)
    assert boost.get_action(state).shape == (1, 1)
    boost.update(lambda x, u: jnp.sum(3 * u))
    # With one learner eta=1, so the action is exactly its prediction.
    np.testing.assert_allclose(boost.controllers[0].params, [[[-.3, .6]]])
    np.testing.assert_allclose(boost.get_action(2*state), [[-1.5]])
