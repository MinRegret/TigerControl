import numpy as np
import jax.numpy as jnp
from tigercontrol.utils.optimizers import SGD


def test_sgd():
    opt = SGD(learning_rate=.2)
    p, g = jnp.array([1., -2.]), jnp.array([.5, -.3])
    np.testing.assert_allclose(opt.update(p, g), [.9, -1.94], atol=1e-6)
    np.testing.assert_allclose(opt.update([p], [g])[0], opt.update(p, g))
