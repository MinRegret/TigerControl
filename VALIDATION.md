# Reproducing the archive checks

See the [installation and test commands](README.md). The [pre-review revision](https://github.com/MinRegret/TigerControl/tree/b1ca0617cbb2198f9d5cb37f725f3d7accbab08f) contains the earlier implementation and original experiment descriptions. The reference text is Hazan and Singh, [Introduction to Online Control, version 1.3](https://www.ehazan.com/control/Online-Control-v1.3.pdf).

## Algorithm checks

| Method | Reference and checks |
| --- | --- |
| LQR | Chapter 5. Both Q and R enter the discrete Riccati equation. Compare the gain and noiseless plan with an independent solve. |
| GPC | Chapter 7 and [Agarwal et al., Algorithm 1](https://arxiv.org/abs/1902.08721). Compare gradients to finite differences of a direct policy replay. The disturbance buffer is oldest first. The controller accounts for the initial state during startup and permits separate policy and replay lengths. Set a radius to project onto a Frobenius ball. |
| BPC | [Gradu, Hallman and Hazan, Algorithm 2](https://arxiv.org/abs/2008.05523). Check perturbation normalization, dimension scaling, delayed feedback and projection. Set `include_bias=False` for the linear policy. The optional affine extension treats the bias as part of the same parameter vector. |
| DynaBoost | [Agarwal et al., Algorithm 1](https://proceedings.mlr.press/v119/agarwal20b.html). Each weak learner receives the gradient at the preceding ensemble prefix. Only the joint action determines the observed disturbance. |
| iLQR | [Li and Todorov](https://www.scitepress.org/papers/2004/11439/11439.pdf). Compare to a short finite-horizon Riccati solution and check nonlinear trajectories on Pendulum and CartPole. The packaged planner uses zero terminal cost and line search. |
| Filtering | Chapter 10. Compare scalar posterior means and covariances after zero, one or multiple transitions and check a partially observed vector example. The filter uses the Joseph covariance update. |
| System identification | Chapter 8 and [Gradu et al., Algorithms 3–4](https://arxiv.org/abs/2008.05523). Check the empirical moments against direct outer products for disjoint blocks and overlapping windows. Test the transition from exploration to feedback and the initialization of disturbance history. |

See [controller checks](tests/test_control_algorithms.py), [dynamics checks](tests/test_environment_dynamics.py), [filter checks](tests/test_filter.py) and [optimizer checks](tigercontrol/utils/optimizers/tests/). Stage costs use the current state and action, followed by a transition. Observation noise and process noise have separate roles. Closed-loop comparisons use matching random draws. Grid search scores the final smoothing window of equal-length trials.

## Scientific reproducibility

### DynaBoost with GPC weak controllers

Linearized losses can drive unconstrained weak learners arbitrarily far. DynaBoost now projects each built-in GPC learner's stacked coefficients onto a Frobenius ball. With $h$ disturbance lags the default radius is $1/\sqrt{h}$. By Cauchy–Schwarz the learned correction then has norm at most the largest disturbance norm in memory. This bound excludes the feedback term $-Kx$. The radius is an implementation choice. It does not imply closed-loop stability or the hypotheses of [Agarwal et al., Theorem 3.2](https://proceedings.mlr.press/v119/agarwal20b/agarwal20b.pdf).

Set a finite positive `radius` in `controller_hyperparams` to override the default. Custom learners remain responsible for their own constraints. Standalone GPC retains its existing behavior.

Run `python scripts/check_boosting.py` after [installation](README.md#running-the-examples). The script uses 20 paired 4,000-step paths with $x_0=0$, $A=0.8$, $B=1$, $K=0$, memory 5 and step size 0.0001. Random-walk increments have standard deviation 0.3 and each new disturbance is clipped to $[-1,1]$. This uses the disturbance law of Figure 1 with a specified scalar plant. The original system draws were unavailable.

| Controller | Mean quadratic stage cost |
| --- | ---: |
| Five-learner DynaBoost, [previous revision](https://github.com/MinRegret/TigerControl/tree/e6e28f651a1686d999f7441a9a8ac0da99851198) | 57.116 |
| Five-learner DynaBoost, new default | 1.514 |
| GPC alone, same radius, four replay transitions | 1.311 |
| GPC alone, same radius, five replay transitions | 1.214 |

The projection removed the large losses in this example. Standalone GPC still won on every path with either replay length. The ensemble's five action slots span four transitions.

### Correction to the bandit-control paper

[Gradu, Hallman and Hazan, §7.1, p. 8](https://proceedings.neurips.cc/paper_files/paper/2020/file/7a1d9028a78f418cb8f01909a348d9b2-Paper.pdf#page=8) gives random-walk increment variance $1/T$ and then approximates it by $0.3^2$. At $T=1000$, the stated variance is $0.001$, so the standard deviation is about **0.0316**. The two variances differ by a factor of 90.

Run `python scripts/check_walk_scale.py` for an independent covariance calculation on the paper's double integrator. With zero initial state and zero initial walk before the first increment, expected mean LQR cost is 8.11 for $1/T$ and 730.27 for $0.3^2$. Figure 1(e) is consistent with the smaller variance. This comparison cannot establish which code generated the original figure.

For the sine experiments the paper uses $\sin(t/(20\pi))$. The [archived notebook](research/notebooks/BPC-GPC-LQR%20Comparison%20on%20Sine%20Noise.ipynb) uses $\sin(t/(2\pi))$. Controller rankings can change with the frequency. The clipped random walk in the boosting example above belongs to a separate experiment.

## Experiments and limits

- The sinusoidal sweep evaluates 75 configurations, 25 exploration seeds and 1,000 steps. It checks a batched implementation against the controller API and displays selected plots. The 100-dimensional experiment caps an invalid exploration radius at 0.99 so the projected decision set exists.
- Run `python research/tutorials/gpc-tiger.py` for a step-by-step comparison against the [independent JAX implementation](research/tutorials/gpc-jax.py). The research tests include the historical three-state pendulum objective.
- The former forecasting package, ENSO file and UCI Indoor data are absent. The adapted [forecasting examples](research/forecasting.py) use seeded synthetic streams. The boosting tutorials retain the four synthetic ARMA cases. The recurrent examples use local JAX models. The control experiments use the packaged registry. These examples do not reproduce the unavailable dataset results.
- The [original Problems notebook](https://github.com/MinRegret/TigerControl/blob/b1ca0617cbb2198f9d5cb37f725f3d7accbab08f/research/tutorials/notebooks/Problems.ipynb) also used retired PyBullet wrappers. Its headless demonstrations now use CartPole and Pendulum. The manual PyBullet programs under `deprecated/environments/pybullet/` are outside the automated suite. Other archived control tests run under pytest.
- Numerical checks cover specific cases. They do not establish theoretical rates, reproduce every publication figure or validate a controller for real hardware.
