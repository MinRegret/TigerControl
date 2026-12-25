"""Bandit perturbation controller for known linear dynamics."""

import jax.numpy as np
from jax import random

from tigercontrol.controllers.core import DisturbanceController
from tigercontrol.controllers.lqr import LQR
from tigercontrol.utils import generate_key


def sample_direction(key, dimension):
    """One independent uniform sample from the parameter unit sphere."""
    v = random.normal(key, (dimension,))
    return v / np.linalg.norm(v)


def bandit_update(params, directions, delayed, cost, t, lr, delta, project=True):
    """Pure Algorithm 2 update for online use and batched JAX rollouts.

    Round t is zero-based. The directions and delay queue contain the
    most recent HH directions and the preceding HH-1 estimates.
    """
    scale = np.where(t >= len(directions), params.size * cost / delta, 0.)
    estimate = scale * directions.sum(axis=0)
    queue = np.concatenate((delayed, estimate[None]))
    params = params - lr / (t + 1)**.75 * queue[0]
    if project:
        radius = 1 - delta
        params *= radius / np.maximum(radius, np.linalg.norm(params))
    return params, queue[1:]


class BPC(DisturbanceController):
    """Gradu, Hallman & Hazan (2020), Algorithm 2.

    H sets the policy memory. HH sets the bandit loss memory and defaults
    to H. The optional affine extension treats bias coordinates as part of
    the same parameter vector, perturbation sphere and projection ball.
    Set include_bias=False for the paper's linear policy.
    """

    def __init__(self, A, B, H=3, HH=None, lr=0.001, delta=0.1,
                 include_bias=True, project=True, K=None):
        if delta <= 0 or (project and delta >= 1):
            raise ValueError("delta must be positive and below 1 when projecting")
        self.A, self.B = np.asarray(A), np.asarray(B)
        self._init_history(*self.B.shape, H, H if HH is None else HH)
        self.lr, self.delta = lr, delta
        self.include_bias, self.project = include_bias, project
        self.K = LQR(A, B).K if K is None else np.asarray(K)
        self.M = np.zeros((H, self.m, self.n))
        self.bias = np.zeros((self.m, 1))
        self.d = self.M.size + (self.m if include_bias else 0)
        self.eps = np.zeros((self.HH,) + self.M.shape)
        self.eps_bias = np.zeros((self.HH,) + self.bias.shape)
        self._delayed = np.zeros((self.HH - 1, self.d))

    def get_action(self, x):
        self._observe(x, self)
        # Each decision has its own independent unit vector, even during
        # warmup. Normalizing an entire history changes the estimator.
        direction = sample_direction(generate_key(), self.d)
        eps = direction[:self.M.size].reshape(self.M.shape)
        self.eps = np.concatenate((self.eps[1:], eps[None]))
        self.u = -self.K @ self.x + np.tensordot(
            self.M + self.delta * eps, self.w[-self.H:], axes=([0, 2], [0, 1]))
        if self.include_bias:
            eps_bias = direction[self.M.size:].reshape(self.bias.shape)
            self.eps_bias = np.concatenate((self.eps_bias[1:], eps_bias[None]))
            self.u += self.bias + self.delta * eps_bias
        return self._action_shape(x)

    def update(self, cost):
        """Use the observed scalar cost, applying gradients HH-1 rounds late."""
        if self.t == 0:
            raise ValueError("Call get_action before update")
        params = self.M.ravel()
        directions = self.eps.reshape(self.HH, -1)
        if self.include_bias:
            params = np.concatenate((params, self.bias.ravel()))
            directions = np.concatenate((directions, self.eps_bias[:, :, 0]), axis=1)
        params, self._delayed = bandit_update(
            params, directions, self._delayed, np.asarray(cost).reshape(()),
            self.t - 1, self.lr, self.delta, self.project)
        self.M = params[:self.M.size].reshape(self.M.shape)
        if self.include_bias:
            self.bias = params[self.M.size:].reshape(self.bias.shape)
