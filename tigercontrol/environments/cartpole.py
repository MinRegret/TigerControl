"""Continuous-force CartPole following the classic Gym dynamics."""

import math

import jax
import jax.numpy as np
import jax.random as random

from tigercontrol.utils import generate_key
from tigercontrol.environments import Environment


C_x = np.diag(np.array([0.2, 0.05, 1.0, 0.05]))
C_u = np.diag(np.array([0.05]))


@jax.jit
def cartpole_basic_loss(x, u):
    x, u = np.asarray(x).reshape(-1), np.asarray(u).reshape(-1)
    return x @ C_x @ x + u @ C_u @ u


class CartPole(Environment):
    """Balance a uniform pole, with zero angle upright and action in [-1, 1]."""

    metadata = {'render.modes': ['human', 'rgb_array'], 'video.frames_per_second': 50}

    def __init__(self, loss=cartpole_basic_loss):
        super().__init__()
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5  # half the pole length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 15 * np.pi / 180
        self.x_threshold = 2.4

        def dynamics(state, u):
            x, x_dot, theta, theta_dot = state
            force = self.force_mag * np.clip(u[0], -1., 1.)
            c, s = np.cos(theta), np.sin(theta)
            temp = (force + self.polemass_length * theta_dot**2 * s) / self.total_mass
            theta_acc = (self.gravity * s - c * temp) / (
                self.length * (4. / 3. - self.masspole * c**2 / self.total_mass)
            )
            x_acc = temp - self.polemass_length * theta_acc * c / self.total_mass
            return state + self.tau * np.array([x_dot, x_acc, theta_dot, theta_acc])

        self._configure(4, 1, dynamics, loss)

    def reset(self):
        self._state = random.uniform(generate_key(), shape=(4,), minval=-0.05, maxval=0.05)
        return self._state

    def step(self, action):
        """Apply the normalized force and return the next state."""
        self._state = self._dynamics(self._state, action)
        return self._state

    def render(self, mode='human'):
        def draw(ax, state):
            from matplotlib.patches import Rectangle
            x, _, theta, _ = state
            ax.set(xlim=(-3, 3), ylim=(-1.5, 1.5))
            ax.axhline(-0.15, color='gray')
            ax.add_patch(Rectangle((x - 0.25, -0.15), 0.5, 0.3, color='black'))
            length = 2 * self.length
            ax.plot([x, x + length * math.sin(theta)], [0, length * math.cos(theta)],
                    'o-', color='tab:orange', linewidth=5)

        return self._render_frame(mode, draw)
