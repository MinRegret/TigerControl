"""Matched scalar random walks for the DynaBoost example in VALIDATION.md."""
from copy import copy

import jax
import jax.numpy as jnp
import numpy as np

from tigercontrol.controllers import DynaBoost, GPC
from tigercontrol.environments import LDS


def walks():
    # Reproduce the first plant in the original 11-plant sensitivity sweep.
    # The same generator first sampled ten more plants and the Gaussian trials.
    rng = np.random.default_rng(2026)
    rng.uniform(-.95, .95, 10)
    rng.uniform(.5, 1.5, 10)
    rng.normal(0., .1, (2000, 11, 20))
    innovations = rng.normal(0., .3, (4000, 11, 20))[:, 0, :]
    paths = np.empty_like(innovations)
    current = np.zeros(20)
    for t, delta in enumerate(innovations):
        current = np.clip(current + delta, -1, 1)
        paths[t] = current
    return jnp.asarray(paths.T)


def mean_cost(model, A, B, path):
    # Carry all time-varying arrays explicitly through the compiled loop.
    boost = isinstance(model, DynaBoost)

    def pack(c, x):
        state = (x, c.x, c.u, c.w)
        if boost:
            return state + (c.past_partial_actions, [a.params for a in c.controllers])
        return state + (c.params,)

    # Run startup normally before scanning. Once the replay window is
    # full, the time counter no longer affects these fixed-step updates.
    c0 = copy(model)
    if boost:
        c0.controllers = [copy(a) for a in model.controllers]
    x0 = jnp.zeros(1)
    initial_cost = 0.
    warmup = c0.HH + 1
    for w in path[:warmup]:
        u = c0.get_action(x0)
        loss = x0 @ x0 + u @ u
        initial_cost += loss
        c0.update(loss)
        x0 = A @ x0 + B @ u + w

    def step(carry, w):
        c = copy(c0)
        x, c.x, c.u, c.w, *params = carry
        if boost:
            c.controllers = [copy(a) for a in model.controllers]
            c.past_partial_actions, weights = params
            for learner, M in zip(c.controllers, weights):
                learner.params = M
        else:
            c.params, = params
        u = c.get_action(x)
        loss = x @ x + u @ u
        c.update(loss)
        return pack(c, A @ x + B @ u + w), loss

    _, losses = jax.lax.scan(step, pack(c0, x0), path[warmup:])
    return (initial_cost + losses.sum()) / len(path)


def main():
    A, B = jnp.array([[.8]]), jnp.eye(1)
    env = LDS(1, 1, system_params={"A": A, "B": B}, initial_state=jnp.zeros(1))
    options = dict(K=jnp.zeros_like(A), H=5, lr=.0001)
    models = {
        "GPC, four transitions": GPC(A, B, HH=4, **options),
        "GPC, five transitions": GPC(A, B, HH=5, **options),
        "GPC, four with projection": GPC(A, B, HH=4, radius=1 / np.sqrt(5), **options),
        "GPC, five with projection": GPC(A, B, HH=5, radius=1 / np.sqrt(5), **options),
        "DynaBoost": DynaBoost(env, "GPC", options, N=5, H=5),
    }
    paths = walks()
    results = {}
    for label, model in models.items():
        run = jax.vmap(lambda path: mean_cost(model, A, B, path))
        results[label] = np.asarray(run(paths))
        print(f"{label}: {results[label].mean():.6f}")
    for label, costs in results.items():
        if label != "DynaBoost":
            print(f"DynaBoost wins against {label}: {(results['DynaBoost'] < costs).sum()}/{len(paths)}")


if __name__ == "__main__":
    main()
