import numpy as np
import pytest

from tigercontrol.utils.filters import KalmanFilter


@pytest.mark.parametrize("n", (0, 1, 3))
def test_posterior(n):
    model = KalmanFilter(1., 2., 1., 1., 3., 1., 2.)
    x, p = 1., 3.
    for _ in range(n):
        x, p = 2*x + 1, 4*p + 1
    expected = x + p/(p+2) * (3-x)
    np.testing.assert_allclose(model.predict(1., 3., n), expected, rtol=1e-6)
    np.testing.assert_allclose(model.x, 1.)
    np.testing.assert_allclose(model.P, 3.)
    np.testing.assert_allclose(model.step(1., 3., n), expected, rtol=1e-6)
    np.testing.assert_allclose(model.P, 2*p/(p+2), rtol=1e-6)


def test_partial_observation():
    model = KalmanFilter([0., 1.], [[1., 1.], [0., 1.]], [[0.], [1.]],
                         [[1., 0.]], np.eye(2), np.zeros((2, 2)), [[1.]])
    np.testing.assert_allclose(model.step(0., 4.), [[3.], [2.]])
    np.testing.assert_allclose(model.P, np.array([[2, 1], [1, 2]]) / 3, atol=1e-6)
    assert np.linalg.eigvalsh(model.P).min() >= 0
