"""Legacy bandit perturbation experiment with a linear disturbance policy."""

from research.controllers.gpc import _StatefulPolicy
from tigercontrol.controllers.bpc import BPC as _BPC


class BPC(_StatefulPolicy):
    def initialize(self, A, B, n, m, H, K, delta, x, initial_lr=1.0):
        policy = _BPC(A, B, H=H, K=K, delta=delta, lr=initial_lr, include_bias=False)
        if (n, m) != (policy.n, policy.m):
            raise ValueError("State and action dimensions must match B")
        self.delta, self.learning_rate = delta, initial_lr
        self._initialize(policy, x, 1 - delta, H)

    @property
    def eps(self):
        return self.policy.eps

    def update(self, c_t, x_new):
        self.policy.lr = self.learning_rate
        self._advance(c_t, x_new)
        return self.u
