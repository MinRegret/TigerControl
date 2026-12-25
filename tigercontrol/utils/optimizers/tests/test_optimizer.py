"""Exercise all packaged optimizers on a deterministic online regression task."""
import jax.numpy as jnp
import numpy as np
import pytest
from tigercontrol.utils.optimizers import SGD, OGD, Adam, Adagrad, ONS


@pytest.mark.parametrize("cls", [SGD, OGD, Adam, Adagrad, ONS])
def test_optimizer(cls):
    opt = cls(learning_rate=.1)
    p = [jnp.array([.5, -.25]), jnp.array([[.75]])]
    for _ in range(100):
        p = opt.update(p, [2 * w for w in p])
    assert [v.shape for v in p] == [(2,), (1, 1)]
    assert all(np.isfinite(v).all() for v in p)
    assert sum(np.sum(v**2) for v in p) < .875
