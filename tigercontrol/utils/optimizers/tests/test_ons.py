import numpy as np
import jax.numpy as jnp
from tigercontrol.utils.optimizers import ONS


def test_ons():
    opt = ONS(learning_rate=.2, eps=1., max_norm=False)
    p, A = jnp.zeros(2), np.eye(2)
    for g in (jnp.array([.5, -.3]), jnp.array([.2, .8])):
        A += np.outer(g, g)
        expected = p - .2 * np.linalg.solve(A, g)
        p = opt.update(p, g)
        np.testing.assert_allclose(p, expected, atol=1e-6)
        np.testing.assert_allclose(opt.Ainv[0] @ A, np.eye(2), atol=1e-6)
    projected = ONS(learning_rate=10, eps=1., project=True, radius=.25)
    np.testing.assert_allclose(projected.update(jnp.zeros(1), jnp.ones(1)), [-.25], atol=1e-5)
