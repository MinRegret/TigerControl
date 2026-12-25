"""Expected LQR costs under the two random-walk scales in Section 7.1
of Gradu, Hallman and Hazan (NeurIPS 2020). See VALIDATION.md.
"""
import numpy as np
from scipy.linalg import solve_discrete_are


def expected_costs(variance, steps):
    A = np.array([[1., 1.], [0., 1.]])
    B = np.array([[0.], [1.]])
    Q, R = np.eye(2), np.eye(1)
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)

    # Stack x_t and w_{t-1}, both initially zero. The same innovation
    # enters w_t = w_{t-1} + eps_t and x_{t+1} = (A-BK)x_t + w_t.
    eye = np.eye(2)
    F = np.block([[A - B @ K, eye], [np.zeros_like(A), eye]])
    noise = np.vstack([eye, eye])
    S = np.zeros((4, 4))
    total = 0.
    for _ in range(steps):
        total += np.trace((Q + K.T @ R @ K) @ S[:2, :2])
        S = F @ S @ F.T + variance * noise @ noise.T
    return total / steps


if __name__ == "__main__":
    T = 1000
    for variance in (1 / T, .3**2):
        print(f"Variance {variance:g}, expected mean stage cost {expected_costs(variance, T):.4f}")
