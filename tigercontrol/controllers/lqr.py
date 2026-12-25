"""Infinite-horizon discrete-time linear quadratic regulation."""

import jax.numpy as np
import numpy as onp
from scipy.linalg import solve_discrete_are

from tigercontrol.controllers.core import Controller


class LQR(Controller):
    """Apply u = -K x for stage costs x' Q x + u' R u."""

    def __init__(self, A, B, Q=None, R=None):
        A, B = onp.asarray(A), onp.asarray(B)
        self.n, self.m = B.shape
        Q = onp.eye(self.n) if Q is None else onp.asarray(Q)
        R = onp.eye(self.m) if R is None else onp.asarray(R)
        # Solve the discrete algebraic Riccati equation and the gain
        # equation together at SciPy precision, then use JAX for actions.
        P = solve_discrete_are(A, B, Q, R)
        self.K = np.asarray(onp.linalg.solve(R + B.T @ P @ B, B.T @ P @ A))
        self.A, self.B = np.asarray(A), np.asarray(B)

    def get_action(self, x):
        return -self.K @ np.asarray(x)

    def update(self, cost=None):
        """The stationary gain does not depend on realized costs."""

    def plan(self, x, T):
        """Roll out the stationary policy for T noiseless transitions."""
        x = np.asarray(x)
        actions = []
        for _ in range(T):
            u = self.get_action(x)
            actions.append(u)
            x = self.A @ x + self.B @ u
        return actions
