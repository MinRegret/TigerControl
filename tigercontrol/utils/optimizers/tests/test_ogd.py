import numpy as np
import jax.numpy as jnp
from tigercontrol.utils.optimizers import OGD


def test_ogd():
    for normalize, scale in [(True, 5.), (False, 1.)]:
        opt = OGD(learning_rate=.25, max_norm=normalize)
        p, g = jnp.zeros(2), jnp.array([3., 4.])
        p = opt.update(opt.update(p, g), g)
        np.testing.assert_allclose(p, -.25*g*(1 + 1/np.sqrt(2))/scale, atol=1e-6)
