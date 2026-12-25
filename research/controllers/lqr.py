"""Legacy LQR interface with the current observation stored by update."""

import jax.numpy as jnp

from tigercontrol.controllers.lqr import LQR as _LQR


class LQR(_LQR):
    def __init__(self):
        self.initialized = False

    def initialize(self, A, B, n, m, x, Q=None, R=None):
        super().__init__(A, B, Q, R)
        if (n, m) != (self.n, self.m):
            raise ValueError("State and action dimensions must match B")
        self.x = jnp.asarray(x)
        self.initialized = True

    def get_action(self, x=None):
        self.u = super().get_action(self.x if x is None else x)
        return self.u

    def update(self, c_t, x_new):
        self.x = jnp.asarray(x_new)
