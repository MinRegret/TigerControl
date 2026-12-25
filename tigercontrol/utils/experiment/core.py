"""Compatibility helpers for the original linear control benchmarks."""

import numpy as np
from jax import random

from tigercontrol.controllers.core import quad_loss
from tigercontrol.tasks import Task
from tigercontrol.utils import generate_key


def get_trajectory(environment, controller, T=100):
    """Return next states, their norms, and the running mean stage cost."""
    task = Task(*environment)
    data = task.run(*controller, timesteps=T)
    states = np.asarray(data['x'][1:])
    averages = np.cumsum(data['cost']) / np.arange(1, T + 1)
    return states, np.linalg.norm(states, axis=1), averages


def to_dataframe(alg, loss):
    import pandas as pd

    inst, avg = loss
    return pd.DataFrame({'Algorithm': alg, 'Time': np.arange(len(inst)),
                         'Instantaneous Cost': inst, 'Average Cost': avg})


class Wgen:
    """Random-walk disturbances with increments of variance 1/T."""

    def __init__(self, n, m, T=500):
        self.t = -1
        increments = random.normal(generate_key(), (T, n, 1)) / np.sqrt(T)
        self.w = np.cumsum(increments, axis=0)

    def next(self):
        self.t += 1
        return self.w[self.t]


def benchmark(A, B, Wgen=Wgen, cost_fn=quad_loss):
    """Compare LQR, GPC and BPC from rest on the same noise sequence.

    Wgen may be a factory taking (n, m), or an instance with a w array.
    Each returned pair contains stage costs and their running means.
    """
    n, m = np.shape(B)
    source = Wgen(n, m) if callable(Wgen) else Wgen
    noise = np.asarray(source.w).reshape(-1, n)

    def disturbances(n, x, u, w, t):
        return noise[t - 1]

    task = Task('LDS', dict(n=n, m=m, system_params={'A': A, 'B': B},
                            initial_state=np.zeros(n), noise_distribution=disturbances))
    results = []
    for name in ('LQR', 'GPC', 'BPC'):
        costs = np.asarray(task.run(name, timesteps=len(noise), loss=cost_fn)['cost'])
        results.append((costs, np.cumsum(costs) / np.arange(1, len(costs) + 1)))
    return tuple(results)


def repeat_benchmark(A, B, Wgen=Wgen, rep=3, cost_fn=quad_loss):
    import pandas as pd

    frames = []
    for _ in range(rep):
        losses = benchmark(A, B, Wgen, cost_fn)
        frames.extend(to_dataframe(name, loss) for name, loss in zip(('LQR', 'GPC', 'BPC'), losses))
    return pd.concat(frames, ignore_index=True)


def plot(title, data, scale='linear'):
    """Plot mean costs by time across repeated benchmark trials."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(ncols=2, figsize=(12, 4))
    for ax, cost in zip(axes, ('Instantaneous Cost', 'Average Cost')):
        means = data.pivot_table(index='Time', columns='Algorithm', values=cost)
        means.plot(ax=ax)
        ax.set(title=title, ylabel=cost, yscale=scale)
    fig.tight_layout()
    return fig
