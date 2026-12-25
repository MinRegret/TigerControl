"""Gradient perturbation controller for known linear dynamics."""

from functools import partial

import jax.numpy as np

from tigercontrol.controllers.core import quad_loss
from tigercontrol.controllers.gpc_v2 import GPC_v2
from tigercontrol.controllers.lqr import LQR

quad = quad_loss


class GPC(GPC_v2):
    """Finite-memory surrogate of Agarwal et al. (2019), Algorithm 1.

    H controls the number of past disturbances in each action. HH controls
    the number of transitions replayed for each gradient. M is ordered from
    oldest to newest, matching w. Set radius for a Frobenius ball constraint.
    """

    def __init__(self, A, B, Q=None, R=None, cost_fn=None, H=3, HH=3, lr=0.0001,
                 K=None, radius=None):
        self.A, self.B = np.asarray(A), np.asarray(B)
        self.n, self.m = self.B.shape
        if K is None:
            K = LQR(A, B, Q, R).K
        if cost_fn is None:
            cost_fn = partial(quad_loss, Q=Q, R=R)
        super().__init__(self, K, H, HH, cost_fn, lr, radius)

    @property
    def M(self):
        return self.params

    @M.setter
    def M(self, value):
        self.params = np.asarray(value)

    def get_action(self, x):
        self.update_history(x)
        return self._action_shape(x)
