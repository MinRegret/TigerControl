"""Joint least-squares regression for the dynamics x_next = A x + B u."""

import jax.numpy as np
from jax import random
import numpy as onp

from tigercontrol.controllers import Controller
from tigercontrol.utils import generate_key


class RegressionSystemID(Controller):
    """Estimate A and B from complete transitions within each episode."""

    def __init__(self):
        self.initialized = False

    def initialize(self, n, m, K=None, learning_rate=0.001):
        self.n, self.m = n, m
        self.K = np.zeros((m, n)) if K is None else np.asarray(K)
        self.lr = learning_rate
        self.stash, self.x_history, self.u_history = [], [], []
        self._next = None
        self.A, self.B = np.eye(n), np.zeros((n, m))
        self.T = 0
        self.initialized = True

    def get_action(self, x_t, done=False):
        """Record the observed state, closing this episode if it is terminal."""
        x = np.asarray(x_t).reshape(self.n)
        u = -self.K @ x + random.rademacher(generate_key(), shape=(self.m,))
        self.x_history.append(x)
        self.u_history.append(u)
        self._next = None
        self.T += 1
        if done:
            self._finish_episode()
        return u[:, None] if np.ndim(x_t) == 2 else u

    def update(self, x_new, done=False):
        """Supply a final successor explicitly when no next action is queried."""
        self._next = np.asarray(x_new).reshape(self.n)
        if done:
            self._finish_episode()

    def _episode(self):
        states = self.x_history + ([] if self._next is None else [self._next])
        return states, self.u_history[:len(states)-1]

    def _finish_episode(self):
        states, actions = self._episode()
        if len(states) > 1:
            self.stash.append((states, actions))
        self.x_history, self.u_history, self._next = [], [], None

    def system_id(self):
        """Repeated fits do not duplicate observations or link across resets."""
        episodes = self.stash + [self._episode()]
        pairs = [(onp.asarray(x), onp.asarray(u)) for x, u in episodes if len(x) > 1]
        if not pairs:
            raise ValueError("Need at least one complete transition")
        design = onp.vstack([onp.hstack((x[:-1], u)) for x, u in pairs])
        targets = onp.vstack([x[1:] for x, u in pairs])
        # Promoting float32 trajectories to float64 cannot recover lost
        # precision. Treat roundoff-sized singular values as unobserved.
        dtype = targets.dtype if onp.issubdtype(targets.dtype, onp.inexact) else float
        cutoff = max(design.shape) * onp.finfo(dtype).eps
        coefficients = onp.linalg.lstsq(design.astype(float), targets, rcond=cutoff)[0]
        self.A = np.asarray(coefficients[:self.n].T)
        self.B = np.asarray(coefficients[self.n:].T)
        return self.A, self.B


if __name__ == "__main__":

    T = 1000
    T_0 = 5000 # system identification
    n, m = 5, 3
    #n, m = 4, 4
    x0 = np.zeros((n, 1))

    def random_matrix(shape):
        m = random.normal(generate_key(), shape=shape)
        return m / np.linalg.norm(m, ord='nuc')

    # LDS specification
    #A, B = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]]), np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    #A, B = np.identity(n), np.identity(m)
    #A = random_matrix((n,n))
    #B = random_matrix((n,m))
    #A, B = 0.9 * A, 0.9 * B

    A = np.array([[9., 1., 0., 0., 0.],
              [0., 9., 0., 0., 0.],
              [0., 0., 5., 1., 0.],
              [0., 0., 0., 5., 0.],
              [0., 0., 0., 0., 1.]])

    A = np.identity(5)

    B = np.array([[1., 0., 0.],
              [0.5, 0.5, 0.],
              [0.5, 0.0, 0.5],
              [0., 1., 0.],
              [0., 0.5, 0.5]])

    A = 0.9 * A / np.linalg.norm(A, ord='nuc')
    B = 0.9 * B / np.linalg.norm(B, ord='nuc')


    #W = np.zeros(T_0 + T)
    W = (np.sin(np.arange((T_0+T)*m)/(20*np.pi)).reshape((T_0+T),m) @ np.ones((m, n))).reshape((T_0+T), n, 1)

    sysid = RegressionSystemID()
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
