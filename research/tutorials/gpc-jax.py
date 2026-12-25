"""Direct JAX implementation of the finite-memory GPC example."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are


A = jnp.array([[1., 1.], [0., 1.]])
B = jnp.array([[0.], [1.]])
T, H, M, lr = 200, 10, 10, .001
P = solve_discrete_are(A, B, np.eye(2), np.eye(1))
K = jnp.asarray(np.linalg.solve(np.eye(1) + B.T @ P @ B, B.T @ P @ A))
W = jnp.sin(jnp.arange(T) / (2 * jnp.pi))[:, None] * jnp.ones((1, 2))


def policy(params, x, history):
    return -K @ x + jnp.einsum("ijk,ik->j", params, history)


def counterfactual_loss(params, history):
    # Replay H transitions at the current parameters and score the last state.
    y = jnp.zeros(2)
    for h in range(H):
        u = policy(params, y, history[h:h+M])
        y = A @ y + B @ u + history[h+M]
    v = policy(params, y, history[-M:])
    return y @ y + v @ v


def evaluate(learning_rate):
    gradient = jax.jit(jax.grad(counterfactual_loss))
    params = jnp.zeros((M, 1, 2))
    history = jnp.zeros((M+H, 2))
    x = jnp.zeros(2)
    losses = []
    for w in W:
        u = policy(params, x, history[-M:])
        losses.append(x @ x + u @ u)
        params -= learning_rate * gradient(params, history)
        x = A @ x + B @ u + w
        history = jnp.concatenate([history[1:], w[None]])
    return np.asarray(losses)


if __name__ == "__main__":
    for name, rate in [("LQR", 0.), ("GPC", lr)]:
        losses = evaluate(rate)
        assert np.isfinite(losses).all()
        print(name, losses.mean())
        plt.plot(losses, label=name)
    plt.legend()
    plt.show()
