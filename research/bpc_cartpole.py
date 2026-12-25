"""Column-vector CartPole interface for the original BPC experiments."""

import jax.numpy as jnp

from tigercontrol.environments import CartPole as _CartPole


class CartPole(_CartPole):
    def __init__(self):
        super().__init__()
        self.theta_threshold_radians = 10 * jnp.pi / 180

    def dynamics_jacobian(self, x, u):
        jac = self.get_dynamics_jacobian()(x, u)
        return jac[:, :self.n], jac[:, self.n:]

    def get_dynamics(self, x=None, u=None):
        if x is None and u is None:
            return super().get_dynamics()
        return self.dynamics_jacobian(x, u)

    def reset(self):
        return super().reset()[:, None]

    def step(self, action):
        state = super().step(action)
        done = (abs(state[0]) > self.x_threshold) | (abs(state[2]) > self.theta_threshold_radians)
        return state[:, None], bool(done)


if __name__ == "__main__":
    env = CartPole()
    print(env.reset())
    for _ in range(10):
        print(env.step(jnp.zeros((1, 1))))
