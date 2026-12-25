"""Exercise every registered environment through the public factory."""

import argparse

import jax.numpy as jnp
import numpy as np
import pytest

import tigercontrol


@pytest.mark.parametrize("env_id", tigercontrol.environment_registry.list_ids())
def test_api(env_id):
    env = tigercontrol.environment(env_id)
    x = env.reset()
    assert x.shape == (env.get_state_dim(),)
    action = jnp.zeros(env.get_action_dim())
    expected = env.get_dynamics()(x, action)
    result = env.step(action)
    actual = result[0] if isinstance(result, tuple) else result
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, env.get_state())
    np.testing.assert_array_equal(env.reset(), env.get_state())
    env.close()


def _exercise(env_id, steps):
    env = tigercontrol.environment(env_id)
    # Keep runs within the angle and velocity scales of the control tasks.
    for t in range(steps):
        if t % 50 == 0:
            env.reset()
        env.step(jnp.full(env.m, 1. if t % 2 == 0 else -1.))
        assert np.isfinite(env.get_state()).all(), (env_id, t)
    env.close()


@pytest.mark.parametrize("env_id", tigercontrol.environment_registry.list_ids())
def test_stress(env_id):
    _exercise(env_id, 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true", help="run for 10000 steps")
    parser.add_argument("--env", choices=["all", *tigercontrol.environment_registry.list_ids()],
                        default="all")
    args = parser.parse_args()
    ids = tigercontrol.environment_registry.list_ids() if args.env == "all" else [args.env]
    for env_id in ids:
        test_api(env_id)
        _exercise(env_id, 10000 if args.stress else 100)
