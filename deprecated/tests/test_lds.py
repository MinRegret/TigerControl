"""LDS with custom process noise and partial or full observations."""

import jax.numpy as jnp
import jax.random as random
import numpy as np
import tigercontrol


def test_lds(steps=1000, show_plot=False, verbose=False):
    n, m, d = 10, 10, 2
    keys = iter(random.split(random.PRNGKey(17), 6))
    matrices = {
        name: random.normal(next(keys), shape)
        for name, shape in {"A": (n, n), "B": (n, m), "C": (d, n), "D": (d, m)}.items()
    }
    # Bound the dynamics including the +0.1 x term in the custom disturbance.
    matrices["A"] *= 0.8 / jnp.linalg.norm(matrices["A"], ord=2)
    A, B, C, D = (matrices[name] for name in "ABCD")
    x0 = random.normal(next(keys), (n,))
    inputs = random.normal(next(keys), (steps, m))

    def process(x, u):
        return 0.1 * x + jnp.cos(u)

    partial = tigercontrol.environment(
        "LDS", n=n, m=m, d=d, partially_observable=True, system_params=matrices,
        initial_state=x0, noise_distribution=lambda x, u: (process(x, u), 0),
    )
    np.testing.assert_allclose(partial.reset(), C @ x0, atol=1e-6)
    u = inputs[0]
    x1 = A @ x0 + B @ u + process(x0, u)
    np.testing.assert_allclose(partial.step(u), C @ x1 + D @ u, atol=1e-5)
    np.testing.assert_allclose(partial.hidden(), x1, atol=1e-6)

    env = tigercontrol.environment(
        "LDS", n=n, m=m, system_params={"A": A, "B": B}, initial_state=x0,
        noise_distribution=process,
    )
    env.reset()
    outputs = np.stack([env.step(u) for u in inputs])
    assert env.T == steps and np.isfinite(outputs).all()
    np.testing.assert_allclose(outputs[0], x1, atol=1e-6)
    np.testing.assert_allclose(outputs[-1], env.hidden())
    if verbose:
        print(env.hidden())
    if show_plot:
        import matplotlib.pyplot as plt
        plt.plot(outputs)
        plt.title("LDS with state-dependent noise")
        plt.show()


if __name__ == "__main__":
    test_lds(show_plot=True)
