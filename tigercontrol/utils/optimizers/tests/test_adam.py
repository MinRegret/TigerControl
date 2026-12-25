import numpy as np
import jax.numpy as jnp
from tigercontrol.utils.optimizers import Adam


def test_adam():
    opt = Adam(learning_rate=.1, max_norm=False)
    p = jnp.array([1., 2.])
    first = opt.update(p, jnp.array([2., -3.]))
    np.testing.assert_allclose(first, [.9, 2.1], atol=2e-6)
    second = opt.update(first, jnp.array([2., -3.]))
    np.testing.assert_allclose(second, [.8, 2.2], atol=3e-6)
    opt.reset()
    np.testing.assert_allclose(opt.update(p, jnp.array([2., -3.])), first)
