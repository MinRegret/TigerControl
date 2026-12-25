"""Explore with random signs, then run LQR on the fitted model."""

import jax.numpy as np

from tigercontrol.controllers import Controller, LQR

if __package__:
    from .regression_sysid import RegressionSystemID
else:
    from regression_sysid import RegressionSystemID


class LQR_SystemID(Controller):
    def __init__(self):
        self.initialized = False

    def initialize(self, n, m, x, T_0, K=None, Q=None, R=None):
        """Use K for exploration and solve the DARE after T_0 transitions."""
        if T_0 < 1 or int(T_0) != T_0:
            raise ValueError("T_0 must be a positive integer")
        self.n, self.m, self.x = n, m, np.asarray(x)
        self.T, self.T_0 = 0, int(T_0)
        self.Q, self.R = Q, R
        self.sys_id = RegressionSystemID()
        self.sys_id.initialize(n, m, K)
        self.K = self.sys_id.K
        self.initialized = True

    def get_action(self):
        if self.T < self.T_0:
            self.u = self.sys_id.get_action(self.x)
        else:
            self.u = self.lqr.get_action(self.x)
        return self.u

    def update(self, c_t, x_new):
        self.T += 1
        self.x = np.asarray(x_new)
        if self.T <= self.T_0:
            self.sys_id.update(self.x)
        if self.T == self.T_0:
            self.A, self.B = self.sys_id.system_id()
            self.lqr = LQR(self.A, self.B, self.Q, self.R)
            self.K = self.lqr.K
