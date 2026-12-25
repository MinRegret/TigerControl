"""Column-vector pendulum with the higher torque limit used in BPC experiments."""

import jax.numpy as jnp
from jax import random

from tigercontrol.environments import Pendulum as _Pendulum
from tigercontrol.utils import generate_key


class Pendulum(_Pendulum):
    def __init__(self, g=10.):
        super().__init__(g=g)
        self.max_torque = 3.

    def dynamics_jacobian(self, x, u):
        jac = self.get_dynamics_jacobian()(x, u)
        return jac[:, :self.n], jac[:, self.n:]

    def get_dynamics(self, x=None, u=None):
        if x is None and u is None:
            return super().get_dynamics()
        return self.dynamics_jacobian(x, u)

    def initialize(self):
        return self.reset()

    def step(self, u):
        state, _, _ = super().step(u)
        return state[:, None]

    def reset(self):
        speed = random.uniform(generate_key(), minval=-1., maxval=1.)
        self._state = jnp.array([0., speed])
        self.last_u = 0.
        return self._state[:, None]


if __name__ == "__main__":
    env = Pendulum()
    print(env.reset())
    for _ in range(10):
        print(env.step(jnp.zeros((1, 1))))
    print(env.get_dynamics(jnp.zeros(2), jnp.zeros(1)))
