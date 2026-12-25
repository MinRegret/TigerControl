"""Headless checks and the original three-state swing-up experiment."""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from research.controllers.ilqr_pendulum_3_state import ILQR_3_State
from research.environments.pendulum_3_state import Pendulum_3_State


def simulate(env, controller, actions, render=False):
    states = [env.reset()]
    total = 0.0
    for action in actions:
        if render:
            env.render()
            time.sleep(1.0 / 30)
        state, cost, done = env.step(action)
        states.append(state)
        total += float(cost)
        if done:
            raise RuntimeError("Unexpected early termination")
    total += float(env.get_terminal_loss()(states[-1], jnp.zeros(1)))
    np.testing.assert_allclose(total, controller.total_cost(states, actions), rtol=1e-5)
    return total


def test_pendulum():
    env = Pendulum_3_State()
    controller = ILQR_3_State()
    controller.initialize(env, max_iterations=6, lamb=1.0, threshold=1e-6)
    x = env.reset()
    actions, positives, initial = controller.plan(x, 40, key=jax.random.PRNGKey(3))
    np.testing.assert_array_equal(env.get_state(), x)
    assert actions.shape == initial.shape == (40, 1)
    assert positives == np.count_nonzero(initial > 0)
    assert np.isfinite(actions).all()
    assert simulate(env, controller, actions) < simulate(env, controller, initial)


def test_pendulum_dynamics_uses_physical_parameters():
    env = Pendulum_3_State(m=3, l=2, g=8, dt=0.1, min_bounds=-2, max_bounds=2)
    x = jnp.array([1.0, 0.0, 0.5])
    u = jnp.array([0.2])
    # Uniform rod. Gravity acts on its center of mass with inertia m*l²/3.
    torque = 2 * np.tanh(0.2)
    speed = 0.5 + 0.1 * (1.5 * 8 / 2 + 3 * torque / (3 * 2**2))
    expected = [np.cos(0.05), -np.sin(0.05), speed]
    np.testing.assert_allclose(env.dynamics(x, u), expected, atol=2e-7)


def test_pendulum_rollout_keeps_terminal_and_final_stage_separate():
    env = Pendulum_3_State()
    x = env.reset()
    inputs = iter([0.1, 0.2, -0.3])
    result = env.rollout(
        lambda _: jnp.array([next(inputs)]), 3,
        dynamics_grad=True, loss_grad=True, loss_hessian=True,
    )
    assert result["x"].shape == (4, 3)
    assert result["dynamics_grad"].shape == (3, 3, 4)
    np.testing.assert_allclose(result["u"][:, 0], [0.1, 0.2, -0.3])
    np.testing.assert_allclose(result["loss_grad"][-1, -1], -0.06)
    np.testing.assert_allclose(result["loss_hessian"][-1], np.diag([0, 2, 0, 0.2]))
    np.testing.assert_allclose(result["terminal_loss_hessian"], np.diag([0, 200, 200, 0]))
    np.testing.assert_array_equal(env.get_state(), x)


def run_experiment(T=300, episodes=10, max_iterations=200, render=False):
    env = Pendulum_3_State()
    controller = ILQR_3_State()
    controller.initialize(env, max_iterations=max_iterations, lamb=1.0, threshold=1e-6)
    try:
        for episode in range(episodes):
            actions, positives, initial = controller.plan(env.reset(), T)
            before = simulate(env, controller, initial)
            after = simulate(env, controller, actions, render)
            print(f"Episode {episode + 1}    cost {before:.5f} -> {after:.5f}")
            for label, u, count in (("initial", initial, positives),
                                    ("planned", actions, np.count_nonzero(actions > 0))):
                print(f"{label}    positive {count}    nonpositive {T - count}    "
                      f"norm {np.linalg.norm(u):.5f}    sum {np.sum(u):.5f}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    run_experiment(args.horizon, args.episodes, args.iterations, args.render)
