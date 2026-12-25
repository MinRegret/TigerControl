"""
Kalman Filter
"""

import jax.numpy as np
import tigercontrol
from tigercontrol.controllers import Controller

class KalmanFilter(Controller):
    """
    Description: Kalman Filter adjusts measurements of a signal based on prior states and
    knowledge of intrinsic equations of the system.

    More precisely, we know that the signal at time t is a linear combination
    of its previous value plus a control signal u(t) and a process noise
    w(t - 1), i.e. x(t + 1) = A x(t) + B u(t) + w(t), and that the
    measurement at time t is a linear combination of the signal value and
    the measurement noise v(t), i.e. z(t) = H x(t) + v(t).

    Based on these, the controller can advance by itself in time using a 'time'
    update and/or incorporate and correct a measurement using a 'measurement'
    update:

    a. Time Update (prediction)
    - Project state ahead: x(t + 1) = A x(t) + B u(t)
    - Project error covariance ahead: P(t) = A P(t - 1) A^T + Q

    b. Measurement Update
    - Compute Kalman Gain: K(t) = P(t) H^T (H P(t) H^T + R)^{-1}
    - Update estimate based on measurement: x(t) = x(t) + K(t) (z(t) - H x(t))
    - Update error covariance: P(t) = (I - K(t) H) P(t)

    where we assume w(t) ~ N(0, Q) and v(t) ~ N(0, R).

    The user must provide estimates for A, B, H, Q and R, as well as initial
    estimates for x(0) and P(0).
    """

    def __init__(self, x, A, B, H, P, Q, R):
        """
        Description:
            Initialize the dynamics of the controller.
        Args:
            x (float/numpy.ndarray): estimate of x(0)
            A (float/numpy.ndarray): past value contribution coefficient
            B (float/numpy.ndarray): control signal contribution coefficient
            H (float/numpy.ndarray): true signal contribution coefficient
            P (float/numpy.ndarray): initial estimate of error covariance P(0)
            Q (float/numpy.ndarray): covariance of controller noise w(t)
            R (float/numpy.ndarray): covariance of environment noise v(t)
        Returns:
            None
        """
        self.x = np.asarray(x, dtype=float).reshape(-1, 1)
        n = self.x.shape[0]
        self.A, self.P, self.Q = [np.asarray(v, dtype=float).reshape(n, n)
                                  for v in (A, P, Q)]
        self.B = np.asarray(B, dtype=float).reshape(n, -1)
        self.H = np.asarray(H, dtype=float).reshape(-1, n)
        m = self.H.shape[0]
        self.R = np.asarray(R, dtype=float).reshape(m, m)
        self.K = np.zeros((n, m))

    def to_ndarray(self, x):
        return np.atleast_2d(np.asarray(x))

    def _posterior(self, u, z, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        u = np.asarray(u).reshape(self.B.shape[1], 1)
        z = np.asarray(z).reshape(self.H.shape[0], 1)
        x, P = self.x, self.P
        for _ in range(n):
            x = self.A @ x + self.B @ u
            P = self.A @ P @ self.A.T + self.Q

        S = self.H @ P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ P).T
        x = x + K @ (z - self.H @ x)
        # Joseph form avoids subtracting two nearly equal covariances.
        J = np.eye(P.shape[0]) - K @ self.H
        P = J @ P @ J.T + K @ self.R @ K.T
        return x, (P + P.T) / 2, K

    def step(self, u, z, n=1):
        """Advance n times with fixed input, then incorporate one measurement."""
        self.x, self.P, self.K = self._posterior(u, z, n)
        return self.x

    def predict(self, u, z, n=1):
        """Return the same posterior mean as step without modifying the filter."""
        return self._posterior(u, z, n)[0]

    def __str__(self):
        return "<KalmanFilter Controller>"
