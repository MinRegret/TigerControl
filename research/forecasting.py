"""Small, offline forecasting examples for the pre-control tutorials.

The original forecasting package and datasets are absent from this tree.
These helpers implement the synthetic exercises independently of the registry.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def arma(ar, ma, innovations):
    """Coefficients are newest lag first, either constant or indexed by time."""
    noise = np.asarray(innovations, dtype=float)
    n = len(noise)
    ar, ma = [np.broadcast_to(c, (n, np.shape(c)[-1])) for c in (ar, ma)]
    values = np.zeros(n)
    for t in range(n):
        y = values[max(0, t-ar.shape[1]):t][::-1]
        e = noise[max(0, t-ma.shape[1]):t][::-1]
        values[t] = noise[t] + ar[t, :len(y)] @ y + ma[t, :len(e)] @ e
    return values


def scenarios(T=10000, seed=42):
    """Stationary, drifting, switched, and correlated-noise ARMA streams."""
    rng = np.random.default_rng(seed)
    start = np.array([.6, -.5, .4, -.4, .3])
    end = np.array([-.4, -.5, .4, .4, .1])
    weights = np.arange(T)[:, None] / T
    switch = weights >= .5
    walk = rng.normal(0, .3, T)
    for t in range(1, T):
        walk[t] = np.clip(walk[t-1] + walk[t], -1, 1)
    return {
        "Stationary": arma(start, [.3, -.2], rng.normal(0, .3, T)),
        "Drift": arma(weights*end + (1-weights)*[.6, -.4, .4, -.5, .4],
                      [.32, -.2], rng.uniform(-.5, .5, T)),
        "Switch": arma(np.where(switch, end, start),
                       np.where(switch, [-.3, .2], [.3, -.2]), rng.uniform(-.5, .5, T)),
        "Random walk": arma([.11, -.5], [.41, -.39, -.685, .1], walk),
    }


def windows(values, p):
    """Build one-step forecasts without exposing the current target."""
    rows = np.lib.stride_tricks.sliding_window_view(np.asarray(values), p + 1)
    return jnp.asarray(rows[:, :-1]), jnp.asarray(rows[:, -1])


@partial(jax.jit, static_argnames=("count", "newton"))
def ensemble(X, y, count=1, newton=False, lr=1e-4):
    """Online regression with sequential convex combinations of linear forecasts.

    A boosted learner sees the squared-loss gradient at the preceding prefix.
    The empty prefix predicts zero. A single unboosted learner uses its own loss.
    ONS starts with a unit metric.
    """
    size = X.shape[1]
    ids = jnp.arange(1, count+1, dtype=X.dtype)
    weights = jnp.zeros((count, size))
    inverse = jnp.tile(jnp.eye(size), (count, 1, 1))

    def step(carry, sample):
        W, P, t = carry
        x, target = sample
        predictions = W @ x
        # alpha_i = 2/(i+1). The prefix forecast is weighted by learner index.
        prefix = jnp.cumsum(ids * predictions) / (ids*(ids+1)/2)
        base = predictions if count == 1 else jnp.concatenate((jnp.zeros(1), prefix[:-1]))
        gradients = 2 * (base - target)[:, None] * x
        if newton:
            v = jnp.einsum("ijk,ik->ij", P, gradients)
            scale = 1 + jnp.sum(v * gradients, axis=1)
            P = P - v[:, :, None] * v[:, None, :] / scale[:, None, None]
            W = W - lr * v / scale[:, None]
        else:
            W = W - lr * gradients / jnp.sqrt(t)
        return (W, P, t+1), (prefix[-1] - target)**2

    return jax.lax.scan(step, (weights, inverse, 1), (X, y))[1]


def recurrent_loss(kind="lstm", hidden=8):
    """Train a small recurrent forecaster on fixed windows of past observations."""
    width = hidden * (4 if kind == "lstm" else 1)
    rng = np.random.default_rng(3)
    weights = [jnp.asarray(rng.normal(0, .15, (hidden+2, width))),
               jnp.asarray(rng.normal(0, .15, hidden))]

    def loss(params, window, target):
        recurrent, output = params

        def advance(state, value):
            h, cell = state
            gates = jnp.append(h, jnp.array([value, 1.])) @ recurrent
            if kind == "lstm":
                i, f, g, o = jnp.split(gates, 4)
                cell = jax.nn.sigmoid(f)*cell + jax.nn.sigmoid(i)*jnp.tanh(g)
                h = jax.nn.sigmoid(o)*jnp.tanh(cell)
            else:
                h = jnp.tanh(gates)
            return (h, cell), None

        zero = jnp.zeros(hidden)
        (h, _), _ = jax.lax.scan(advance, (zero, zero), window)
        return (h @ output - target)**2

    return weights, jax.jit(jax.value_and_grad(loss))
