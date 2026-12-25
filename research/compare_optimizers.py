"""Compare LSTM updates on the same seeded ARMA series."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from tigercontrol.utils.optimizers import Adam, OGD, ONS

if __package__:
    from .forecasting import recurrent_loss, scenarios, windows
else:
    from forecasting import recurrent_loss, scenarios, windows


def test_ons(show=False, steps=2000):
    X, y = windows(scenarios(steps + 8)["Stationary"], 8)
    initial, gradient = recurrent_loss(hidden=3)
    gradient(initial, X[0], y[0])[0].block_until_ready()
    for cls in [OGD, ONS, Adam]:
        opt = cls(learning_rate=.01)
        params = initial
        losses = []
        start = perf_counter()
        for x, target in zip(X, y):
            loss, g = gradient(params, x, target)
            losses.append(float(loss))
            params = opt.update(params, g)
        assert np.isfinite(losses).all() and len(losses) == steps
        print(cls.__name__, "MSE", np.mean(losses), "seconds", perf_counter() - start)
        if show:
            plt.semilogy(np.cumsum(losses) / np.arange(1, steps+1), label=cls.__name__)
    if show:
        plt.legend()
        plt.ylabel("Running MSE")
        plt.show()


if __name__ == "__main__":
    test_ons(show=True)
