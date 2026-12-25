"""Compare registered controllers using common disturbances per environment."""

import numpy as np

from tigercontrol.tasks import Task


def _entries(specs):
    if isinstance(specs, str):
        return [(specs, {})]
    if isinstance(specs, dict):
        return specs.items()
    return [(name, {}) for name in (specs or [])]


class Experiment:
    """Run and visualize finite-horizon control experiments.

    Example
        exp = Experiment('LDS', ['LQR', 'GPC'], timesteps=50)
        print(exp.scoreboard())
        exp.graph()
    """

    def __init__(self, environment=None, controllers=None, timesteps=100):
        self.initialize(environment, controllers, timesteps)

    def initialize(self, environments=None, controllers=None, timesteps=100, loss=None):
        """Configure environment and controller IDs, or mappings to parameters."""
        self.timesteps, self.loss = timesteps, loss
        self.environments, self.controllers, self.results = {}, {}, {}
        for env_id, params in _entries(environments):
            self.add_environment(env_id, params)
        for controller_id, params in _entries(controllers):
            self.add_controller(controller_id, params)
        return self

    def add_environment(self, environment_id, params=None, name=None):
        name = name or environment_id
        self.environments[name] = Task(environment_id, params)
        for controller in self.controllers:
            self.results.pop((name, controller), None)

    def add_controller(self, controller_id, params=None, name=None):
        name = name or controller_id
        self.controllers[name] = (controller_id, dict(params or {}))
        for env in self.environments:
            self.results.pop((env, name), None)

    def run(self):
        """Execute new pairs only, sharing cached trajectories across views."""
        if not self.environments or not self.controllers:
            raise ValueError("Add at least one environment and controller")
        for env, task in self.environments.items():
            for name, (controller_id, params) in self.controllers.items():
                if (env, name) not in self.results:
                    self.results[env, name] = task.run(controller_id, params, self.timesteps, self.loss)
        return self.results

    def scoreboard(self):
        """Return mean stage costs, with environments as rows."""
        import pandas as pd

        results = self.run()
        return pd.DataFrame({
            controller: {env: float(results[env, controller]['cost'].mean()) for env in self.environments}
            for controller in self.controllers
        })

    def graph(self, yscale='linear'):
        """Plot the running mean cost of each controller in each environment."""
        import matplotlib.pyplot as plt

        results = self.run()
        fig, axes = plt.subplots(len(self.environments), 1, squeeze=False,
                                 figsize=(8, 3 * len(self.environments)))
        t = np.arange(1, self.timesteps + 1)
        for env, ax in zip(self.environments, axes[:, 0]):
            for name in self.controllers:
                cost = np.asarray(results[env, name]['cost'])
                ax.plot(t, cost.cumsum() / t, label=name)
            ax.set(title=env, xlabel='Step', ylabel='Mean stage cost', yscale=yscale)
            ax.legend()
        fig.tight_layout()
        return fig

    def help(self):
        print(self.__doc__)
