"""Finite grid search for closed-loop control costs."""

from itertools import product
import math

from jax import random
import numpy as np

from tigercontrol.tasks import Task
from tigercontrol.utils import generate_key


class GridSearch:
    def search(self, controller_id, controller_params, environment_id, environment_params,
               loss, search_space, trials=None, smoothing=10, min_steps=100, verbose=0,
               start_steps=None):
        """Minimize the mean stage loss over the final smoothing steps.

        Every candidate sees the same initial state and disturbance draws
        over max(min_steps, smoothing) steps. Pass a positive trials count
        to sample a subset of the Cartesian product without replacement.
        The legacy start_steps spelling is accepted for min_steps.
        """
        if start_steps is not None:
            min_steps = start_steps
        if smoothing < 1 or min_steps < 1 or (trials is not None and trials < 1):
            raise ValueError("smoothing, min_steps and trials must be positive")
        candidates = list(product(*search_space.values()))
        if not candidates:
            raise ValueError("Each search parameter must have at least one candidate")

        task = Task(environment_id, environment_params)
        if trials is not None and trials < len(candidates):
            indices = random.permutation(generate_key(), len(candidates))[:trials]
            candidates = [candidates[int(i)] for i in indices]

        best_params, best_loss = None, math.inf
        for values in candidates:
            params = dict(controller_params or {})
            params.update(zip(search_space, values))
            result = task.run(controller_id, params, max(min_steps, smoothing), loss)
            score = float(np.mean(np.asarray(result['cost'][-smoothing:]), dtype=float))
            if verbose:
                print(params, score)
            if math.isfinite(score) and score < best_loss:
                best_params, best_loss = params, score
        if best_params is None:
            raise ValueError("No candidate produced a finite loss")
        return best_params, best_loss
