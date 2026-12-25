# TigerControl

TigerControl is a research framework for comparing controllers on simulated dynamical systems. **This public archive is read-only.** Its successor [DeLuca](https://github.com/MinRegret/deluca) is also archived.

The [original revision](https://github.com/MinRegret/TigerControl/tree/b1ca0617cbb2198f9d5cb37f725f3d7accbab08f) preserves the historical code and notebooks. The corrected version changes some results. See the [validation notes](VALIDATION.md) for references, implementation choices and limits on reproduction.

[Scientific reproducibility](VALIDATION.md#scientific-reproducibility) covers the DynaBoost projection, its comparison with GPC and the random-walk variance correction in the bandit-control paper.

## Running the examples

From a checkout on Linux with Python 3.12, run the following commands.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt -e .
python -m pip check
python -m pytest -q
python scripts/check_notebooks.py
```

The notebook runner executes each of the 14 notebooks in a fresh IPython process without saving output. Start with the [quick start](research/tutorials/notebooks/QuickStart.ipynb) or the [LQR and GPC comparison](research/tutorials/notebooks/LQR%20vs.%20GPC.ipynb).

## Comparing controllers

```python
import tigercontrol as tc

tc.set_key(7)
trial = tc.Experiment(
    {"LDS": {"n": 2, "m": 1, "noise_distribution": "normal", "noise_magnitude": 0.1}},
    ["LQR", "GPC", "BPC"],
    timesteps=100,
)
print(trial.scoreboard())
```

The scoreboard reports mean stage costs. Each controller sees the same system and disturbance draws. Use `tc.environment("LDS")` for an environment instance, `tc.controller("LQR")` for a controller class and `tc.planner("ILQR")` for the trajectory planner.

The supported simulations are LDS, CartPole, Pendulum, DoublePendulum and Quadcopter. The earlier PyBullet wrappers under `deprecated/` and the generated historical documentation describe retired interfaces.

[Introduction to Online Control](https://www.ehazan.com/control/) · [Apache License 2.0](LICENSE)
