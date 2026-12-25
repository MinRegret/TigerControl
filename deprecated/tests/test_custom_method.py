"""Register and evaluate a custom zero-input controller on an LDS."""

import jax.numpy as jnp
import numpy as np
import tigercontrol


def test_custom_controller(steps=1000, show_plot=False):
    n = m = 2
    env = tigercontrol.environment(
        "LDS", n=n, m=m, system_params={"A": 0.99 * jnp.eye(n)},
        initial_state=jnp.ones(n),
    )

    class Custom(tigercontrol.CustomController):
        def get_action(self, x):
            return jnp.zeros((m, 1))

        def update(self, y):
            pass

    name = "DeprecatedCustomZeroController"
    tigercontrol.register_custom_controller(Custom, name)
    try:
        controller = tigercontrol.controller(name)()
        assert isinstance(controller, Custom)
        x = env.reset()
        results = []
        for _ in range(steps):
            x = env.step(controller.get_action(x))
            controller.update(x)
            results.append(x)
        expected = 0.99 ** np.arange(1, steps + 1)[:, None] * np.ones((1, n))
        np.testing.assert_allclose(results, expected, rtol=2e-5, atol=1e-7)
    finally:
        del tigercontrol.controller_registry.custom[name]

    if show_plot:
        import matplotlib.pyplot as plt
        plt.plot(results)
        plt.title("Zero-input controller on a stable LDS")
        plt.show()


if __name__ == "__main__":
    test_custom_controller()
