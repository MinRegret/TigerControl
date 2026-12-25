"""Legacy full-state LDS supporting named subsets of the noise inputs."""

from inspect import signature

import jax.numpy as jnp
from jax import random

from tigercontrol.environments.lds import LDS as _LDS
from tigercontrol.utils import generate_key


class LDS(_LDS):
    def __init__(self):
        self.initialized = False

    def initialize(self, n, m, noise_distribution=None, noise_magnitude=1.0,
                   A=None, B=None, initial_state=None):
        def matrix(value, shape):
            if value is not None:
                return value
            sampled = random.normal(generate_key(), shape)
            return 0.99 * sampled / jnp.linalg.norm(sampled, ord="nuc")

        distribution = noise_distribution
        if callable(noise_distribution):
            names = signature(noise_distribution).parameters
            if set(names) <= {"n", "x", "u", "w", "t"}:
                def distribution(n, x, u, w, t):
                    values = dict(n=n, x=x, u=u, w=w, t=t)
                    return noise_distribution(**{k: values[k] for k in names})

        matrices = {"A": matrix(A, (n, n)), "B": matrix(B, (n, m))}
        super().__init__(n=n, m=m, noise_distribution=distribution,
                         noise_magnitude=noise_magnitude, system_params=matrices,
                         initial_state=initial_state)
        return self.reset()
