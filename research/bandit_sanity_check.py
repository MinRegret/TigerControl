"""Run the quadratic BCO-with-memory example, with a fixed random seed."""

import jax
import jax.numpy as jnp
from tigercontrol.utils import set_key

if __package__:
    from .controllers.bandit_memory import BanditMemory
else:
    from controllers.bandit_memory import BanditMemory


def run(T=10000, d=3, H=3, seed=0):
    """Evaluate T consecutive windows of the quadratic memory loss."""
    set_key(seed)
    mag = 10.

    @jax.jit
    def loss(x):
        return jnp.sum(x.sum(axis=0)**2) / (mag * H * jnp.sqrt(d))

    bandit = BanditMemory(x_init=jnp.full((H, d), mag), d=d, H=H, f=loss,
                          delta=.05, initial_lr=.002, magnitude=mag * d**.5)
    return jnp.stack([bandit.step()[2] for _ in range(T)])


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    losses = run()
    print("Mean loss over first and final 100 windows", losses[:100].mean(), losses[-100:].mean())
    plt.plot(losses)
    plt.title("Bandit with memory sanity check")
    plt.show()
