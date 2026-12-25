import numpy as np
import jax.numpy as jnp
from tigercontrol.utils.optimizers import Adagrad


def test_adagrad():
    opt = Adagrad(learning_rate=.2, max_norm=False)
    p, g = jnp.zeros(2), jnp.array([0., -2.])
    p = opt.update(opt.update(p, g), g)
    np.testing.assert_allclose(p, [0, .4/np.sqrt(4.001) + .4/np.sqrt(8.001)], atol=1e-6)
