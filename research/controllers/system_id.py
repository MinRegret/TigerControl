"""Moment-based identification of fully observed linear systems."""

import jax.numpy as np
from jax import random
import numpy as onp

from tigercontrol.controllers import Controller
from tigercontrol.utils import generate_key


class SystemID(Controller):
    """Estimate A and B from Rademacher inputs around a known feedback gain.

    See Gradu et al. (2020), Algorithm 3 and Hazan, Chapter 8. The controller
    records a state with every action. Calling update also includes the last
    post-action state, even when there is no further action.
    """

    def __init__(self):
        self.initialized = False

    def initialize(self, n, m, K=None, k=None, T_0=None, gamma=0.001):
        if k is not None and (k < 1 or int(k) != k):
            raise ValueError("k must be a positive integer")
        if gamma < 0:
            raise ValueError("gamma must be nonnegative")
        self.n, self.m = n, m
        self.K = np.zeros((m, n)) if K is None else np.asarray(K)
        self.k, self.T_0, self.gamma = k, T_0, gamma
        self.eta, self.x_history = [], []
        self._next = None
        self.T = 0
        self.initialized = True

    def get_action(self, x_t):
        x = np.asarray(x_t).reshape(self.n)
        eta = random.rademacher(generate_key(), shape=(self.m,))
        self.eta.append(eta)
        self.x_history.append(x)
        self._next = None
        self.T += 1
        u = -self.K @ x + eta
        return u[:, None] if np.ndim(x_t) == 2 else u

    def update(self, x_new):
        self._next = np.asarray(x_new).reshape(self.n)

    def system_id(self, blocks=False):
        """Use overlapping windows, or disjoint (k+1)-step blocks as in Ch. 8."""
        states = self.x_history + ([] if self._next is None else [self._next])
        x = onp.asarray(states, dtype=float)
        eta = onp.asarray(self.eta, dtype=float)
        k = max(1, int(.15 * self.T)) if self.k is None else int(self.k)
        if len(x) < k + 2:
            raise ValueError("Need at least k + 1 complete transitions")
        starts = onp.arange(0, len(x) - k - 1, k + 1 if blocks else 1)
        # All moments use the same starting controls and denominator.
        signs = eta[starts]
        moments = [x[starts + j + 1].T @ signs / len(starts) for j in range(k + 1)]
        B = moments[0]
        C0 = onp.hstack(moments[:-1])
        C1 = onp.hstack(moments[1:])
        # Solve C1 = (A - BK) C0. Augment the design to implement ridge
        # without inverting potentially singular normal equations.
        if self.gamma:
            C0 = onp.hstack((C0, onp.sqrt(self.gamma) * onp.eye(self.n)))
            C1 = onp.hstack((C1, onp.zeros((self.n, self.n))))
        closed_loop = onp.linalg.lstsq(C0.T, C1.T, rcond=None)[0].T
        return np.asarray(closed_loop + B @ onp.asarray(self.K)), np.asarray(B)


if __name__ == "__main__":

    T = 1000
    T_0 = 10000 # system identification
    n, m = 5, 3
    #n, m = 4, 4
    x0 = np.zeros((n, 1))

    # LDS specification
    #A, B = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]]), np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    #A, B = np.identity(n), np.identity(m)
    #A = random.normal(generate_key(), shape=(n,n))
    #A = A / np.linalg.norm(A, ord='nuc')
    #A, B = 0.9 * A, 0.9 * B

    A = np.array([[9., 1., 0., 0., 0.],
              [0., 9., 0., 0., 0.],
              [0., 0., 5., 1., 0.],
              [0., 0., 0., 5., 0.],
              [0., 0., 0., 0., 1.]])

    #A = np.identity(5)

    B = np.array([[1., 0., 0.],
              [0.5, 0.5, 0.],
              [0.5, 0.0, 0.5],
              [0., 1., 0.],
              [0., 0.5, 0.5]])

    A = 0.9 * A / np.linalg.norm(A, ord='nuc')
    B = 0.9 * B / np.linalg.norm(B, ord='nuc')


    #W = np.zeros(T_0 + T)
    W = (np.sin(np.arange((T_0+T)*m)/(20*np.pi)).reshape((T_0+T),m) @ np.ones((m, n))).reshape((T_0+T), n, 1)

    sysid = SystemID()
    sysid.initialize(n, m)
    x = x0
    for t in range(T_0):
        u = sysid.get_action(x)
        x = A @ x + B @ u + W[t]
    A_id, B_id = sysid.system_id()
    print("A versus A_id")
    print(A)
    print(A_id)
    print("B versus B_id")
    print(B)
    print(B_id)
    print("max diff for A, B: ", np.max(np.abs(A - A_id)), np.max(np.abs(B - B_id)))
    print("norm diff for A, B: ", np.linalg.norm(A - A_id), np.linalg.norm(B - B_id))
