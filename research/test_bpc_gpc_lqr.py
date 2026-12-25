"""Compare BPC, GPC and LQR under identical sinusoidal disturbances."""

import numpy as np

from tigercontrol.controllers.bpc import BPC
from tigercontrol.controllers.gpc import GPC
from tigercontrol.controllers.lqr import LQR

if __package__:
    from .test_gpc_lqr import experiment, main
else:
    from test_gpc_lqr import experiment, main


def test_bpc_gpc_lqr():
    trials = experiment((LQR, GPC, BPC), T=48, rep=2)
    for result in trials.values():
        assert result.shape == (2, 2, 48)
        assert np.isfinite(result).all() and (result >= 0).all()
        np.testing.assert_allclose(result[:, 1, -1], result[:, 0].mean(axis=1), rtol=1e-6)
    for name in ("GPC", "LQR"):
        np.testing.assert_allclose(trials[name][0], trials[name][1])
    # Independent bandit perturbations produce different actions in each run.
    assert not np.allclose(trials["BPC"][0, 0], trials["BPC"][1, 0])


if __name__ == "__main__":
    main((LQR, GPC, BPC))
