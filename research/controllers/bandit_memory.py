"""BCO with memory, Algorithm 1 of Gradu, Hallman and Hazan (NeurIPS 2020)."""

from collections import deque

import jax
import jax.numpy as jnp
from jax import random

from tigercontrol.controllers.bpc import sample_direction
from tigercontrol.utils import generate_key


class BanditMemory:
    """Optimize losses on the last H perturbed decisions.

    x_init is a chronological (H, d) history. For the paper's initialization,
    repeat one starting point H times. The first step evaluates round H.
    Use a fixed perturbation radius and learning rate initial_lr / t**0.75.
    If magnitude is supplied, K is a ball containing the unit ball.
    """

    def __init__(self, x_init, d, H, f=None, delta=0.1, initial_lr=0.1, magnitude=None):
        x_init = jnp.asarray(x_init)
        if min(H, d) < 1 or x_init.shape != (H, d):
            raise ValueError("x_init must have shape (H, d) with positive H and d")
        if not 0 < delta < 1 or initial_lr <= 0:
            raise ValueError("Expected 0 < delta < 1 and a positive learning rate")
        if magnitude is not None and magnitude < 1:
            raise ValueError("The decision ball must contain the unit ball")
        self.d, self.H, self.f = d, H, f
        self.delta, self.initial_lr, self.magnitude = delta, initial_lr, magnitude
        self.t = H - 1
        self.x = self._project(x_init)
        self.u = jax.vmap(lambda key: sample_direction(key, d))(random.split(generate_key(), H))
        self._delay = deque([jnp.zeros(d)] * (H - 1))

    def _project(self, point):
        if self.magnitude is None:
            return point
        radius = (1 - self.delta) * self.magnitude
        norms = jnp.linalg.norm(point, axis=-1, keepdims=True)
        return point * (radius / jnp.maximum(radius, norms))

    def step(self, f_t=None):
        """Return the next center, the played point and the observed loss."""
        if (f_t is None) == (self.f is None):
            raise ValueError("Supply a loss at initialization or at each step")
        f = self.f if f_t is None else f_t
        history = self.x + self.delta * self.u
        loss = jnp.asarray(f(history)).reshape(())
        self.t += 1
        # Each round samples one independent direction on the d-sphere.
        # The estimate from round t is applied H-1 rounds later.
        estimate = (self.d / self.delta) * loss * self.u.sum(axis=0)
        self._delay.append(estimate)
        lr = self.initial_lr / self.t**0.75
        next_x = self._project(self.x[-1] - lr * self._delay.popleft())
        next_u = sample_direction(generate_key(), self.d)
        self.x = jnp.concatenate((self.x[1:], next_x[None]))
        self.u = jnp.concatenate((self.u[1:], next_u[None]))
        return next_x, history[-1], loss
