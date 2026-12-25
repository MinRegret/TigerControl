"""Inverted rod with a continuous sine/cosine angle representation."""

import jax
import jax.numpy as np

from tigercontrol.environments import Environment
from tigercontrol.environments.core import angle_normalize


class Pendulum_3_State(Environment):
    """State [sin(theta), cos(theta), angular velocity], zero angle upright.

    Inputs are unconstrained commands. The applied torque is a smooth tanh
    transformation into [min_bounds, max_bounds], as in the original example.
    """

    metadata = {'render.modes': ['human', 'rgb_array'], 'video.frames_per_second': 30}

    def __init__(self, dt=0.02, min_bounds=-7.25, max_bounds=7.25,
                 m=1.0, l=1.0, g=9.80665):
        super().__init__()
        if min(m, l, dt) <= 0 or min_bounds >= max_bounds:
            raise ValueError("Invalid pendulum parameters or torque bounds")
        self.min_bounds, self.max_bounds = min_bounds, max_bounds
        self.dt, self.g, self.mass, self.length = dt, g, m, l
        self.angle_normalize = angle_normalize

        def dynamics(x, u):
            torque = self.tensor_constrain(u[0], min_bounds, max_bounds)
            sine, cosine, speed = x
            theta = np.arctan2(sine, cosine)
            angle = theta + speed * dt
            acceleration = 1.5 * g / l * np.sin(theta) + 3.0 * torque / (m * l**2)
            return np.array([np.sin(angle), np.cos(angle), speed + dt * acceleration])

        def stage(x, u):
            return (x[1] - 1.0)**2 + 0.1 * u[0]**2

        def terminal(x, u):
            return 100.0 * ((x[1] - 1.0)**2 + x[2]**2)

        self._configure(3, 1, dynamics, stage)
        self._terminal_loss = jax.jit(terminal)
        # Joint [x, u] layout for compatibility. There is no terminal action.
        def derivative(transform):
            fn = transform(lambda z: terminal(z[:3], z[3:]))
            return jax.jit(lambda x, u: fn(np.hstack((x, u)) * 1.0))

        self._terminal_loss_grad = derivative(jax.grad)
        self._terminal_loss_hessian = derivative(jax.hessian)

    def rollout(self, controller, T, dynamics_grad=False, loss_grad=False, loss_hessian=False):
        """T stage derivatives plus the separate terminal value at x_T."""
        result = super().rollout(controller, T, dynamics_grad, loss_grad, loss_hessian)
        x, u = result['x'], result['u']
        last = self._dynamics(x[-1], u[-1]) if T else self.get_state()
        result['x'] = np.vstack((x, last))
        zero = np.zeros(self.m)
        if loss_grad:
            result['terminal_loss_grad'] = self._terminal_loss_grad(last, zero)
        if loss_hessian:
            result['terminal_loss_hessian'] = self._terminal_loss_hessian(last, zero)
        return result

    def step(self, u):
        u = np.asarray(u).reshape(1)
        self.last_u = self.tensor_constrain(u[0], self.min_bounds, self.max_bounds)
        cost = self._loss(self._state, u)
        self._state = self._dynamics(self._state, u)
        return self._state, cost, False

    def reset(self):
        self._state = np.array([0.0, -1.0, 0.0])
        self.last_u = 0.0
        return self._state

    def render(self, mode='human'):
        def draw(ax, state):
            ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
            ax.plot([0, -state[0]], [0, state[1]], 'o-', color='tab:red', linewidth=8)
            ax.set_title(f"Torque {float(self.last_u):.2f} N m")

        return self._render_frame(mode, draw)

    @staticmethod
    def tensor_constrain(u, min_bounds, max_bounds):
        half = (max_bounds - min_bounds) / 2.0
        return half * np.tanh(u) + (max_bounds + min_bounds) / 2.0

    def dynamics(self, x, u):
        return self._dynamics(x, u)
