"""The synthetic tutorials predict from prior observations only."""
import numpy as np

from research.forecasting import arma, ensemble, windows


def test_lag_order_and_partial_ensembles():
    values = arma([.5, .1], [-.25], [1., 2., 3., 4.])
    np.testing.assert_allclose(values, [1., 2.25, 3.725, 5.3375])
    x, y = windows(values, 2)
    np.testing.assert_allclose(x, [[1., 2.25], [2.25, 3.725]])
    np.testing.assert_allclose(y, values[2:])
    for newton in (True, False):
        single = ensemble(x, y, count=1, newton=newton, lr=.01)
        boosted = ensemble(x, y, count=5, newton=newton, lr=.01)
        np.testing.assert_allclose(single[0], y[0]**2)
        np.testing.assert_allclose(boosted[0], single[0])
        assert np.isfinite(boosted).all()
