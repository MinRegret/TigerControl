"""Closed-loop search and benchmark regression tests."""

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

import tigercontrol
from tigercontrol.experiments import Experiment
from tigercontrol.tasks import Task
from tigercontrol.utils.autotuning import GridSearch
from tigercontrol.utils.experiment import Wgen, get_trajectory, repeat_benchmark


def quadratic(x, u):
    return jnp.sum(x**2) + jnp.sum(u**2)


def scalar_system():
    return {'n': 1, 'm': 1, 'initial_state': [1.], 'system_params': {'A': [[.5]], 'B': [[1.]]}}


def test_grid_search_gpc_honors_zero_score_and_stage_index():
    fixed = {'H': 1, 'HH': 1, 'lr': 0.}
    # K=0.5 drives x to zero in one step. Only the two final costs count.
    params, score = GridSearch().search(
        'GPC', fixed, 'LDS', scalar_system(), quadratic,
        {'K': [jnp.array([[.5]]), jnp.array([[0.]])]}, min_steps=3, smoothing=2)
    assert score == 0.
    assert_allclose(params['K'], [[.5]])
    assert 'K' not in fixed


def test_grid_search_only_runs_requested_trials():
    calls = []

    def cost(x, u):
        calls.append(float(x[0]))
        return quadratic(x, u)

    _, score = GridSearch().search(
        'LQR', None, 'LDS', scalar_system(), cost,
        {'R': [jnp.array([[v]]) for v in (1., 2., 3.)]}, trials=2, start_steps=4, smoothing=2)
    assert np.isfinite(score)
    assert len(calls) == 8
    assert calls[0] == calls[4] == 1.


def test_grid_search_rejects_invalid_trials_and_empty_options():
    for space, trials in [({'H': []}, None), ({'H': [1]}, 0)]:
        with pytest.raises(ValueError):
            GridSearch().search('GPC', {}, 'LDS', scalar_system(), quadratic, space, trials=trials)


def test_experiment_replays_common_noise_independent_of_controller_rng():
    import matplotlib.pyplot as plt

    config = dict(scalar_system(), noise_distribution='normal', noise_magnitude=.1)
    exp = Experiment()
    exp.initialize(environments={'LDS': config}, controllers=['LQR'], timesteps=5)
    original = exp.run()['LDS', 'LQR']
    exp.add_controller('BPC', {'H': 1}, name='bandit')
    scores = exp.scoreboard()
    assert exp.results['LDS', 'LQR'] is original

    def noise(trial):
        x = trial['x']
        return x[1:] - .5 * x[:-1] - trial['u']

    assert_allclose(noise(original), noise(exp.results['LDS', 'bandit']), atol=1e-7)
    assert_allclose(scores.loc['LDS', 'LQR'], original['cost'].mean())
    figure = exp.graph()
    assert len(figure.axes[0].lines) == 2
    plt.close(figure)


def test_task_restores_global_rng_on_failure():
    task = Task('LDS', scalar_system())
    original = tigercontrol.GLOBAL_RANDOM_KEY
    with pytest.raises(TypeError):
        task.run('LQR', {'unknown': True})
    np.testing.assert_array_equal(tigercontrol.GLOBAL_RANDOM_KEY, original)


def test_trajectory_and_repeated_benchmark():
    config = scalar_system()
    states, norms, avg = get_trajectory(('LDS', config), ('LQR', None), T=4)
    assert states.shape == (4, 1)
    assert_allclose(norms, abs(states[:, 0]))
    assert len(avg) == 4 and avg[0] >= 1.
    data = repeat_benchmark([[.5]], [[1.]], Wgen(1, 1, T=4), rep=2)
    assert len(data) == 24
    assert set(data['Algorithm']) == {'LQR', 'GPC', 'BPC'}
    assert np.isfinite(data['Average Cost']).all()
