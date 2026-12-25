"""Torque-driven pendulum with a uniform rod of unit length and mass."""

import math

import jax
import jax.numpy as np
import jax.random as random

from tigercontrol.utils import generate_key
from tigercontrol.environments import Environment
from tigercontrol.environments.core import angle_normalize


@jax.jit
def pendulum_squared_loss(x, u):
    return angle_normalize(x[0])**2 + 0.1 * np.asarray(u).reshape(-1)[0]**2


class Pendulum(Environment):
    """Swing up to zero angle using forward Euler and a bounded torque.

    As in the control book's swing-up example, each step charges c(x_t, u_t).
    Here the angle is measured from upright and the pendulum is a rod, so
    gravity acts at L/2 and the inertia about the pivot is m L² / 3.
    """

    metadata = {'render.modes': ['human', 'rgb_array'], 'video.frames_per_second': 30}

    def __init__(self, g=10.0, loss=pendulum_squared_loss):
        super().__init__()
        self.max_speed = 20.
        self.max_torque = 1.
        self.dt = 0.05
        self.g = g
        self.angle_normalize = angle_normalize

        def dynamics(x, u):
            theta, speed = x
            torque = np.clip(u[0], -self.max_torque, self.max_torque)
            acceleration = 1.5 * self.g * np.sin(theta) + 3. * torque
            return np.array([
                angle_normalize(theta + self.dt * speed),
                np.clip(speed + self.dt * acceleration, -self.max_speed, self.max_speed),
            ])

        self._configure(2, 1, dynamics, loss)

    def step(self, u):
        self.last_u = np.clip(np.asarray(u).reshape(-1)[0], -self.max_torque, self.max_torque)
        cost = self._loss(self._state, u)
        self._state = self._dynamics(self._state, u)
        return self._state, cost, False

    def reset(self):
        theta = random.uniform(generate_key(), minval=-np.pi, maxval=np.pi)
        speed = random.uniform(generate_key(), minval=-1., maxval=1.)
        self._state = np.array([theta, speed])
        self.last_u = 0.
        return self._state

    def render(self, mode='human'):
        def draw(ax, state):
            theta = state[0]
            ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
            ax.plot([0, -math.sin(theta)], [0, math.cos(theta)], 'o-',
                    color='tab:red', linewidth=8)
            ax.set_title(f"Torque {float(self.last_u):.2f} N m")

        return self._render_frame(mode, draw)
