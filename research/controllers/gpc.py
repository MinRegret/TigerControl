"""Legacy gradient perturbation experiment by Gradu, Hazan and Majumdar."""

import jax.numpy as jnp
from jax import random

from tigercontrol.controllers.core import Controller, quad_loss, update_noise
from tigercontrol.controllers.gpc import GPC as _GPC
from tigercontrol.utils import generate_key


class _StatefulPolicy(Controller):
    """Adapt get_action(x), update(cost) to get_action(), update(cost, x_next)."""

    def __init__(self):
        self.initialized = False

    def _initialize(self, policy, x, norm, history):
        self.policy = policy
        self.A, self.B, self.K = policy.A, policy.B, policy.K
        self.n, self.m, self.H = policy.n, policy.m, policy.H
        self.x = jnp.zeros(self.n) if x is None else jnp.asarray(x).reshape(self.n)
        self.u = jnp.zeros(self.m)
        self.T = 1
        self.w_past = jnp.zeros((history, self.n))
        direction = random.normal(generate_key(), policy.M.shape)
        self.M = norm * direction / jnp.linalg.norm(direction)
        self._played = False
        self.initialized = True

    @property
    def M(self):
        return self.policy.M

    @M.setter
    def M(self, value):
        self.policy.M = jnp.asarray(value)

    def get_action(self):
        if not self._played:
            self.u = self.policy.get_action(self.x)
            self._played = True
        return self.u

    def _advance(self, c_t, x_new):
        if not self._played:
            raise RuntimeError("Call get_action() before update()")
        self.policy.update(cost=c_t)
        self.x = jnp.asarray(x_new).reshape(self.n)
        # Expose the newest disturbance immediately. The packaged controller
        # consumes it on the next get_action, so leave its own history intact.
        self.w_past = update_noise(
            self.w_past, self.x, self.u, self.policy, self.policy.x.ravel()
        )
        self._played = False
        self.T += 1


class GPC(_StatefulPolicy):
    compatibles = set()

    def initialize(self, A, B, H=3, HH=30, K=None, x=None, loss_fn=None, M_norm=0.1):
        self.loss_fn = quad_loss if loss_fn is None else loss_fn
        self.HH, self.M_norm = HH, M_norm
        self.learning_rate = 1.0
        # HH historically counts the whole disturbance window, including
        # the H disturbances needed to form the first action.
        if HH < H:
            raise ValueError("HH must cover at least H disturbances")
        policy = _GPC(A, B, H=H, HH=max(1, HH - H), K=K, radius=M_norm,
                      cost_fn=lambda y, u: self.loss_fn(y.ravel(), u.ravel()))
        self._initialize(policy, x, M_norm, HH)

    def update(self, c_t, x_new):
        self.policy.lr = self.learning_rate / (self.T + 1)**0.5
        self._advance(c_t, x_new)
