"""Two-phase bandit control with unknown dynamics."""

import jax.numpy as np

from tigercontrol.controllers import BPC, Controller

if __package__:
    from .system_id import SystemID
else:
    from system_id import SystemID


class BPC_SystemID(Controller):
    """Gradu, Hallman & Hazan (2020), Algorithms 3 and 4."""

    def __init__(self):
        self.initialized = False

    def initialize(self, n, m, H, K, T_0, delta, x, sys_id=None, initial_lr=1.0):
        if T_0 < 2 or int(T_0) != T_0:
            raise ValueError("Identification requires at least two transitions")
        self.n, self.m, self.x = n, m, np.asarray(x)
        self.T, self.T_0, self.H = 0, int(T_0), H
        self.delta, self.learning_rate = delta, initial_lr
        self.K = np.zeros((m, n)) if K is None else np.asarray(K)
        self.sys_id = SystemID() if sys_id is None else sys_id
        if isinstance(self.sys_id, SystemID):
            self.sys_id.initialize(n, m, self.K, k=max(1, self.T_0 // 10), T_0=self.T_0)
        else:
            self.sys_id.initialize(n, m, self.K)
        self.initialized = True

    def get_action(self):
        if self.T < self.T_0:
            self.u = self.sys_id.get_action(self.x)
        else:
            self.u = self.bpc.get_action(self.x)
        return self.u

    def update(self, c_t, x_new):
        self.T += 1
        self.x = np.asarray(x_new)
        if self.T <= self.T_0:
            self.sys_id.update(self.x)
            if self.T == self.T_0:
                self.A, self.B = self.sys_id.system_id()
                self.bpc = BPC(self.A, self.B, H=self.H, K=self.K, lr=self.learning_rate,
                               delta=self.delta, include_bias=False)
                # Algorithm 4 seeds the new phase with its starting state.
                self.bpc.w = self.bpc.w.at[-1].set(self.x.reshape(self.n, 1))
            return
        self.bpc.update(c_t)
        return self.u

    @property
    def M(self):
        return self.bpc.M

    @property
    def w_past(self):
        return self.bpc.w[-self.H:, :, 0]
