"""
Double pendulum environment, taken from OpenAI Gym
"""
import math

import jax.numpy as np
import jax.random as random

from tigercontrol.utils import generate_key
from tigercontrol.environments import Environment
from tigercontrol.environments.core import angle_normalize

__copyright__ = "Copyright 2013, RLPy http://acl.mit.edu/RLPy"
__credits__ = ["Alborz Geramifard", "Robert H. Klein", "Christoph Dann",
               "William Dabney", "Jonathan P. How"]
__license__ = "BSD 3-Clause"
__author__ = "Christoph Dann <cdann@cdann.de>"

# SOURCE:
# https://github.com/rlpy/rlpy/blob/master/rlpy/Domains/Acrobot.py

class DoublePendulum(Environment):

    """
    Acrobot is a 2-link pendulum with only the second joint actuated.
    Initially, both links point downwards. The goal is to swing the
    end-effector at a height at least the length of one link above the base.
    Both links can swing freely and can pass by each other, i.e., they don't
    collide when they have the same angle.
    The state is [theta1, theta2, angular_velocity1, angular_velocity2].
    Angle one is measured from downward and angle two relative to link one.
    The input is a continuous joint torque clipped to [-1, 1].
    """

    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second' : 15
    }

    dt = .2

    LINK_LENGTH_1 = 1.  # [m]
    LINK_LENGTH_2 = 1.  # [m]
    LINK_MASS_1 = 1.  #: [kg] mass of link 1
    LINK_MASS_2 = 1.  #: [kg] mass of link 2
    LINK_COM_POS_1 = 0.5  #: [m] position of the center of mass of link 1
    LINK_COM_POS_2 = 0.5  #: [m] position of the center of mass of link 2
    LINK_MOI = 1.  #: moments of inertia for both links

    MAX_VEL_1 = 4 * np.pi
    MAX_VEL_2 = 9 * np.pi

    def __init__(self, loss=None):
        super().__init__()

        def dynamics(x, u):
            torque = np.clip(u[0], -1., 1.)
            ns = self._rk4(self._dsdt, np.append(x, torque), [0, self.dt])
            limits = np.array([self.MAX_VEL_1, self.MAX_VEL_2])
            return np.concatenate((angle_normalize(ns[:2]), np.clip(ns[2:], -limits, limits)))

        self._configure(4, 1, dynamics, loss)

    def reset(self):
        self.state = random.uniform(generate_key(), minval=-0.1, maxval=0.1, shape=(4,))
        return self.state


    def _rk4(self, derivs, y0, t):
        """(self._dsdt, s_augmented, [0, self.dt])
        Integrate 1D or ND system of ODEs using 4-th order Runge-Kutta.
        """
        yout = y0
        for i in range(len(t) - 1):
            thist = t[i]
            dt = t[i + 1] - thist
            dt2 = dt / 2.0
            k1 = np.asarray(derivs(yout, thist))
            k2 = np.asarray(derivs(yout + dt2 * k1, thist + dt2))
            k3 = np.asarray(derivs(yout + dt2 * k2, thist + dt2))
            k4 = np.asarray(derivs(yout + dt * k3, thist + dt))
            yout = yout + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return yout[:4]

    def _dsdt(self, s_augmented, t):
        m1 = self.LINK_MASS_1
        m2 = self.LINK_MASS_2
        l1 = self.LINK_LENGTH_1
        lc1 = self.LINK_COM_POS_1
        lc2 = self.LINK_COM_POS_2
        I1 = self.LINK_MOI
        I2 = self.LINK_MOI
        g = 9.8
        a = s_augmented[-1]
        s = s_augmented[:-1]
        theta1 = s[0]
        theta2 = s[1]
        dtheta1 = s[2]
        dtheta2 = s[3]
        d1 = m1 * lc1 ** 2 + m2 * \
            (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * np.cos(theta2)) + I1 + I2
        d2 = m2 * (lc2 ** 2 + l1 * lc2 * np.cos(theta2)) + I2
        phi2 = m2 * lc2 * g * np.sin(theta1 + theta2)
        phi1 = - m2 * l1 * lc2 * dtheta2 ** 2 * np.sin(theta2) \
               - 2 * m2 * l1 * lc2 * dtheta2 * dtheta1 * np.sin(theta2)  \
            + (m1 * lc1 + m2 * l1) * g * np.sin(theta1) + phi2
        ddtheta2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dtheta1 ** 2 * np.sin(theta2) - phi2) \
            / (m2 * lc2 ** 2 + I2 - d2 ** 2 / d1)
        ddtheta1 = -(d2 * ddtheta2 + phi1) / d1
        return np.array([dtheta1, dtheta2, ddtheta1, ddtheta2, 0.])

    def step(self, a):
        self.state = self._dynamics(self.state, a)
        terminal = self._terminal()
        reward = -1. if not terminal else 0.
        return self.state, reward, terminal, {}

    def _terminal(self):
        s = self.state
        return bool(-np.cos(s[0]) - np.cos(s[1] + s[0]) > 1.)

    def render(self, mode='human'):
        def draw(ax, state):
            a, b = state[:2]
            x1 = self.LINK_LENGTH_1 * math.sin(a)
            y1 = -self.LINK_LENGTH_1 * math.cos(a)
            x2 = x1 + self.LINK_LENGTH_2 * math.sin(a + b)
            y2 = y1 - self.LINK_LENGTH_2 * math.cos(a + b)
            ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
            ax.axhline(1, color='gray')
            ax.plot([0, x1, x2], [0, y1, y2], 'o-', color='teal', linewidth=6)

        return self._render_frame(mode, draw)
