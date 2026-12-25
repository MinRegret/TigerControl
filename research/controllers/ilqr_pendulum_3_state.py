"""Three-state pendulum iLQR with a random warm start and terminal penalty."""

import jax
import jax.numpy as np
from jax import random

from tigercontrol.controllers.ilqr import ILQR
from tigercontrol.utils import generate_key


class ILQR_3_State(ILQR):
    """Preserve the research example's initialize/plan interface."""

    def __init__(self):
        self.initialized = False

    def initialize(self, env, max_iterations=50, lamb=0.1, threshold=0.01, loss=None):
        super().__init__(env, max_iterations, lamb, threshold, loss)
        self.initialized = True
        self.terminal_L = env.get_terminal_loss()
        dynamics = env.get_dynamics()
        n, m = self.dim_x, self.dim_u

        def terminal(x):
            return self.terminal_L(x, np.zeros(m, dtype=x.dtype))

        @jax.jit
        def backward(x_T, F, C, c, damping):
            # Use the terminal gradient and Hessian only as the initial
            # cost-to-go. All T stage derivatives remain in the recursion.
            initial = jax.hessian(terminal)(x_T), jax.grad(terminal)(x_T)

            def step(carry, data):
                K, k, V, v = self._lqr_iteration(*data, *carry, damping)
                return (V, v), (K, k)

            _, gains = jax.lax.scan(step, initial, (F, C, c), reverse=True)
            return gains

        self._terminal_backward = backward

        @jax.jit
        def trajectory(x0, x_ref, u_ref, K, k, alpha):
            x, u = self._forward(x0, x_ref, u_ref, K, k, alpha)
            x_T = dynamics(x[-1], u[-1])
            cost = self._total(np.concatenate((x, u), axis=1)) + terminal(x_T)
            return x, u, x_T, cost

        self._trajectory = trajectory

    def total_cost(self, x, u):
        """Evaluate T stage losses plus the terminal loss on T+1 states."""
        x, u = np.asarray(x), np.asarray(u)
        if len(x) != len(u) + 1:
            raise ValueError("Expected one more state than action")
        return super().total_cost(x[:-1], u) + self.terminal_L(x[-1], np.zeros(self.dim_u))

    def plan(self, x_0, T, key=None):
        """Return optimized inputs, number of positive initial inputs, and initial inputs."""
        if not self.initialized:
            raise RuntimeError("Call initialize() before plan()")
        if T < 1:
            raise ValueError("T must be positive")
        n, m = self.dim_x, self.dim_u
        x0 = np.asarray(x_0).reshape(n) * 1.0
        initial = random.uniform(
            generate_key() if key is None else key, shape=(T, m), dtype=x0.dtype,
            minval=self.env.min_bounds, maxval=self.env.max_bounds,
        )
        x, u, x_T, cost = self._trajectory(
            x0, np.zeros((T, n), x0.dtype), initial, np.zeros((T, m, n), x0.dtype),
            np.zeros_like(initial), 1.0,
        )
        damping = self.lamb
        for _ in range(self.max_iterations):
            derivatives = self._linearization(T, x, u)
            K, k = self._terminal_backward(x_T, *derivatives, damping)
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                trial = self._trajectory(x0, x, u, K, k, alpha)
                if trial[-1] < cost:
                    improvement = float(cost - trial[-1]) / max(abs(float(cost)), 1e-12)
                    x, u, x_T, cost = trial
                    damping *= 0.5
                    break
            else:
                damping = max(1e-6, damping * 8.0)
                if damping >= 1e5:
                    break
                continue
            if self.threshold and improvement < self.threshold:
                break
        return u, int(np.count_nonzero(initial > 0)), initial

    def reduce_state(self, state):
        sine, cosine, speed = state
        return np.array([np.arctan2(sine, cosine), speed])
