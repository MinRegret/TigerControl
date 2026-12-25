"""Linear dynamical systems with optional process and observation noise."""

from inspect import signature

import jax.numpy as np
import jax.random as random

from tigercontrol.utils import generate_key
from tigercontrol.environments import Environment


def quadratic_loss(x, u):
    return x @ x + u @ u


def _noise_vector(value, dim):
    """Allow scalar disturbances as well as flat and column vectors."""
    return np.broadcast_to(np.asarray(value).reshape(-1), (dim,))


class LDS(Environment):
    """Simulate x_{t+1} = A x_t + B u_t + w_t.

    With partial observations, reset returns C x_0 + v_0 and each step
    returns C x_{t+1} + D u_t + v_{t+1}. D defaults to zero. The nominal
    transition and derivatives always operate on the full state.

    Supply exact A, B, C, D matrices via system_params. Unspecified A, B,
    C are sampled independently and scaled to spectral norm one. Disturbances
    are zero by default, 'normal', 'uniform' in [-1, 1], or callable. Supported
    callbacks take (), (x, u), or (n, x, u, w, t), where w is the previous
    unscaled process noise and t counts transitions starting at one. Return a
    scalar or vector for w, or (w, v) for partial observations. A partial
    reset samples v at t=0 with zero action and ignores the process sample.
    """

    def __init__(self, n=3, m=2, d=None, partially_observable=False,
                 noise_distribution=None, noise_magnitude=1., system_params=None,
                 initial_state=None, loss=quadratic_loss):
        super().__init__()
        params = {} if system_params is None else system_params
        if d is not None and not partially_observable:
            raise ValueError("d requires partially_observable=True")
        if partially_observable and d is None:
            d = next((len(params[k]) for k in ('C', 'D') if k in params), n)
        if n <= 0 or m <= 0 or (d is not None and d <= 0):
            raise ValueError("State, action and observation dimensions must be positive")

        def matrix(name, shape):
            if name in params:
                value = np.asarray(params[name])
                if value.shape != shape:
                    raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
                return value
            if name == 'D':
                return np.zeros(shape)
            value = random.normal(generate_key(), shape)
            return value / np.linalg.norm(value, ord=2)

        self.A = matrix('A', (n, n))
        self.B = matrix('B', (n, m))
        self._configure(n, m, lambda x, u: self.A @ x + self.B @ u, loss)
        self.d = d
        self.partially_observable = partially_observable
        if partially_observable:
            self.C = matrix('C', (d, n))
            self.D = matrix('D', (d, m))
            self.observation_space = (d,)

        if initial_state is None:
            initial_state = random.normal(generate_key(), (n,))
        self._initial_state = np.asarray(initial_state).reshape(n)
        self.x = self._initial_state
        self.noise_magnitude = noise_magnitude
        self.T = 0
        self.prev_noise = np.zeros(self.n)
        self.noise = self._make_noise(noise_distribution)

    def initialize(self, n, m, noise_distribution=None, noise_magnitude=1.,
                   A=None, B=None, initial_state=None, **kwargs):
        """Reinitialize using the interface in the original LDS tutorials."""
        params = dict(kwargs.pop('system_params', {}))
        if A is not None:
            params['A'] = A
        if B is not None:
            params['B'] = B
        self.__init__(n, m, noise_distribution=noise_distribution, noise_magnitude=noise_magnitude,
                      system_params=params, initial_state=initial_state, **kwargs)
        return self.reset()

    @property
    def x(self):
        return self._state

    @x.setter
    def x(self, value):
        self._state = value

    def _make_noise(self, distribution):
        if callable(distribution):
            sig = signature(distribution)
            for count in (5, 2, 0):
                try:
                    sig.bind(*([None] * count))
                except TypeError:
                    continue
                if count == 5:
                    return lambda x, u: distribution(self.n, x, u, self.prev_noise, self.T)
                if count == 2:
                    return distribution
                return lambda x, u: distribution()
            raise ValueError("Expected noise function of (), (x, u), or (n, x, u, w, t)")
        if distribution is None:
            return lambda x, u: 0.
        if distribution == 'normal':
            def sample(dim):
                return random.normal(generate_key(), (dim,))
        elif distribution == 'uniform':
            def sample(dim):
                return random.uniform(generate_key(), (dim,), minval=-1., maxval=1.)
        else:
            raise ValueError("Unknown noise distribution")
        if self.partially_observable:
            return lambda x, u: (sample(self.n), sample(self.d))
        return lambda x, u: sample(self.n)

    def _disturbances(self, u):
        noise = self.noise(self.x, u)
        if self.partially_observable and isinstance(noise, tuple):
            w, v = noise
            return _noise_vector(w, self.n), _noise_vector(v, self.d)
        return _noise_vector(noise, self.n), 0.

    def reset(self):
        self.T = 0
        self.x = self._initial_state
        self.prev_noise = np.zeros(self.n)
        if self.partially_observable:
            _, v = self._disturbances(np.zeros(self.m))
            return self.C @ self.x + self.noise_magnitude * v
        return self.x

    def step(self, u):
        u = np.asarray(u).reshape(self.m)
        self.T += 1
        w, v = self._disturbances(u)
        self.prev_noise = w
        self.x = self._dynamics(self.x, u) + self.noise_magnitude * w
        if self.partially_observable:
            return self.C @ self.x + self.D @ u + self.noise_magnitude * v
        return self.x

    def hidden(self):
        """Return the full state, including under partial observation."""
        return self.x
