"""Repeatable closed-loop control trials for experiments and grid search."""

from inspect import signature

import jax.numpy as jnp
from jax import random

import tigercontrol
from tigercontrol.controllers.core import quad_loss
from tigercontrol.utils import generate_key, get_global_key


class Task:
    """Run controllers on a common system with a shared environment random stream.

    Repeated calls replay TigerControl's random draws. Noise callbacks that
    maintain independent external state must manage their own reproducibility.
    """

    def __init__(self, environment_id, environment_params=None):
        self.environment_id = environment_id
        self.environment_params = dict(environment_params or {})
        self.env_key, self.controller_key = random.split(generate_key())

    def run(self, controller_id, controller_params=None, timesteps=100, loss=None):
        """Return T+1 states, T actions and T pre-transition stage costs."""
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        saved = get_global_key()
        env = None
        try:
            # Isolate controller randomness (e.g. BPC perturbations) from
            # environment randomness, including disturbances at future steps.
            tigercontrol.GLOBAL_RANDOM_KEY = self.env_key
            env = tigercontrol.environment(self.environment_id, **self.environment_params)
            if getattr(env, 'partially_observable', False):
                raise ValueError("Control benchmarks require a fully observed system")
            x = env.reset()
            env_key = get_global_key()
            tigercontrol.GLOBAL_RANDOM_KEY = self.controller_key
            if loss is None:
                loss = env.get_loss() or quad_loss
            controller = _controller(controller_id, controller_params, env, loss)

            states, actions, costs = [x], [], []
            for _ in range(timesteps):
                u = jnp.asarray(controller.get_action(x)).reshape(env.m)
                cost = jnp.asarray(loss(x, u)).reshape(())
                controller.update(cost)
                controller_key = get_global_key()
                tigercontrol.GLOBAL_RANDOM_KEY = env_key
                step = env.step(u)
                x = step[0] if isinstance(step, tuple) else step
                env_key = get_global_key()
                tigercontrol.GLOBAL_RANDOM_KEY = controller_key
                states.append(x)
                actions.append(u)
                costs.append(cost)
            return {'x': jnp.stack(states), 'u': jnp.stack(actions), 'cost': jnp.stack(costs)}
        finally:
            tigercontrol.GLOBAL_RANDOM_KEY = saved
            if env is not None:
                env.close()


def _controller(controller_id, params, env, loss):
    """Pass model information required by the registered constructor."""
    controller = tigercontrol.controller(controller_id)
    args = signature(controller).parameters
    kwargs = dict(params or {})
    if 'A' in args and 'B' in args:
        if not hasattr(env, 'A') or not hasattr(env, 'B'):
            raise ValueError(f"{controller_id} requires linear dynamics")
        kwargs.setdefault('A', env.A)
        kwargs.setdefault('B', env.B)
    if 'env' in args:
        kwargs.setdefault('env', env)
    if 'cost_fn' in args:
        # The disturbance controllers replay column vectors internally.
        kwargs.setdefault('cost_fn', lambda x, u: loss(x.reshape(-1), u.reshape(-1)))
    return controller(**kwargs)
