"""DynaBoost 1 from Agarwal et al., Boosting for Control (2020)."""

import math

import jax
import jax.numpy as np

from tigercontrol.controllers.core import DisturbanceController, action_loss, dynamics, quad_loss
from tigercontrol.controllers.gpc_v2 import GPC_v2
from tigercontrol.controllers.registration import controller


class DynaBoost(DisturbanceController):
    """Boost weak controllers by linearizing losses at successive prefixes.

    Use 'GPC' for environment-based disturbance-action learners or supply
    an environment-based class with params, determine_action and update_params.
    Only the ensemble observes transitions.

    A linear loss can drive an unconstrained weak learner arbitrarily far.
    Built-in GPC learners project their stacked disturbance coefficients
    onto a Frobenius ball after each update. Pass a finite positive
    controller_hyperparams['radius'] to choose its radius. The default
    (also used for None) is 1/sqrt(h), where h is the learner's disturbance
    memory. By Cauchy-Schwarz this bounds the learned correction by the
    largest disturbance norm in memory. It does not bound the feedback
    term -Kx or guarantee stability. Custom learners supply their own
    constraints.
    """

    def __init__(self, env, controller_id='GPC', controller_hyperparams=None,
                 N=3, H=3, cost_fn=quad_loss):
        if N < 1:
            raise ValueError("DynaBoost needs at least one learner")
        self.N, self.env, self.cost_fn = N, env, cost_fn
        params = dict(controller_hyperparams or {})
        weak = controller_id
        if controller_id in ('GPC', 'GPC_v2'):
            weak = GPC_v2
        elif isinstance(controller_id, str):
            weak = controller(controller_id)
        if weak is GPC_v2 and 'HH' in params:
            params.setdefault('look_back', params.pop('HH'))
        self.controllers = [weak(env=env, **params) for _ in range(N)]
        if weak is GPC_v2:
            for learner in self.controllers:
                if learner.radius is None:
                    learner.radius = 1.0 / math.sqrt(learner.H)
                elif not math.isfinite(learner.radius):
                    raise ValueError("radius must be finite and positive")
        memory = max(getattr(learner, 'H', H) for learner in self.controllers)
        self._init_history(env.n, env.m, H, memory)
        self.past_partial_actions = np.zeros((N + 1, H, self.m, 1))
        self._history_ready = False
        self.grad_action = jax.grad(action_loss)
        self._prefix_gradient = jax.jit(jax.vmap(
            lambda actions, w: self.grad_action(actions, w, H, env, cost_fn),
            in_axes=(0, None)))

    def get_partial_actions(self, x):
        """Return the zero action followed by each weighted prefix."""
        partial = np.zeros((self.m, 1))
        actions = [partial]
        for i, learner in enumerate(self.controllers):
            prediction = learner.determine_action(learner.params, x, self.w)
            eta = 2 / (i + 2)
            partial = (1 - eta) * partial + eta * prediction
            actions.append(partial)
        return np.stack(actions)

    def get_grads(self, partial_actions, w, cost_fn=None):
        # Learner i receives the gradient at prefix i-1, excluding itself.
        if cost_fn is None:
            return self._prefix_gradient(partial_actions[:-1], w)
        return np.stack([self.grad_action(actions, w, self.H, self.env, cost_fn)
                         for actions in partial_actions[:-1]])

    def _linear_loss(self, params, weights, learner):
        """Evaluate the H-term linear loss on a weak policy's actions."""
        y = np.zeros_like(self.x)
        value = 0.
        for h in range(self.H - 1, -1, -1):
            w = self.w[:-h] if h else self.w
            action = learner.determine_action(params, y, w)
            value += np.vdot(weights[-h-1], action)
            if h:
                y = dynamics(self.env, y, action) + self.w[-h]
        return value

    def update_params(self, cost_fn=None, cost_val=None):
        weights = self.get_grads(self.past_partial_actions, self.w, cost_fn)
        for learner, gradient in zip(self.controllers, weights):
            direction = jax.grad(self._linear_loss)(learner.params, gradient, learner)
            learner.update_params(grad=direction)

    def update(self, cost=None):
        """A callable overrides the configured full-information loss."""
        self.update_params(cost_fn=cost if callable(cost) else None)

    def update_history(self, x):
        self._observe(x, self.env)
        partials = self.get_partial_actions(self.x)
        self.u = partials[-1]
        self.past_partial_actions = np.concatenate(
            (self.past_partial_actions[:, 1:], partials[:, None]), axis=1)
        self._history_ready = True

    def get_action(self, x):
        if not self._history_ready:
            self.update_history(x)
        self._history_ready = False
        return self._action_shape(x)
