"""Exercise the registered controllers through their public online API."""

import argparse

import jax.numpy as jnp
import numpy as np

import tigercontrol
from tigercontrol.environments import LDS


def run_controller(ctrl_id, steps):
    A, B = .8 * jnp.eye(3), jnp.eye(3, 2)
    params = {'A': A, 'B': B}
    if ctrl_id == 'DynaBoost':
        params = dict(env=LDS(3, 2, system_params=params),
                      controller_id='GPC', controller_hyperparams={'H': 2})
    ctrl = tigercontrol.controller(ctrl_id)(**params)
    x = jnp.ones(3)
    for t in range(steps):
        u = ctrl.get_action(x)
        assert u.shape == (2,)
        assert np.all(np.isfinite(u))
        ctrl.update(x @ x + u @ u)
        x = A @ x + B @ u + .1 * jnp.sin(t)


def test_controllers():
    for ctrl_id in ('LQR', 'GPC', 'BPC', 'DynaBoost'):
        run_controller(ctrl_id, steps=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true", help="run 10000 steps")
    parser.add_argument("--ctrl", default="all", help="controller name")
    args = parser.parse_args()
    ids = tigercontrol.controller_registry.list_ids() if args.ctrl == "all" else [args.ctrl]
    for name in ids:
        run_controller(name, steps=10000 if args.stress else 8)
