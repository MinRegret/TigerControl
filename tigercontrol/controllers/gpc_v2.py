"""Environment-based gradient perturbation controller."""

import jax
import jax.numpy as np

from tigercontrol.controllers.core import DisturbanceController, policy_loss, quad_loss


class GPC_v2(DisturbanceController):
    """Disturbance-action policy with an arbitrary differentiable model.

    Explicitly call update_history(x) before querying get_action(x). The
    latter is side-effect free for use as a weak learner in DynaBoost.
    """

    def __init__(self, env, K=None, H=3, look_back=3, cost_fn=quad_loss, lr=0.001,
                 radius=None):
        self._init_history(env.n, env.m, H, look_back)
        self.env, self.lr, self.look_back = env, lr, look_back
        if radius is not None and radius <= 0:
            raise ValueError("radius must be positive")
        self.radius = radius
        self.K = np.zeros((self.m, self.n)) if K is None else np.asarray(K)
        self.params = np.zeros((H, self.m, self.n))
        self.cost_fn = cost_fn
        self.grad_policy = jax.grad(policy_loss)

        def loss(params, w, initial, elapsed):
            return policy_loss(params, self.determine_action, w, look_back, env,
                               cost_fn, initial, elapsed)

        self._gradient = jax.jit(jax.grad(loss))

    def determine_action(self, params, x, w):
        return -self.K @ x + np.tensordot(params, w[-self.H:], axes=([0, 2], [0, 1]))

    def grad(self, params, w, cost_t=None):
        elapsed = self.t - 1
        initial = self.initial_state if elapsed <= self.look_back else np.zeros_like(self.x)
        if cost_t is None:
            return self._gradient(params, w, initial, elapsed)
        return self.grad_policy(params, self.determine_action, w, self.look_back,
                                self.env, cost_t, initial, elapsed)

    def update_params(self, grad=None, cost_fn=None):
        if grad is None:
            grad = self.grad(self.params, self.w, cost_fn)
        if np.shape(grad) != self.params.shape:
            raise ValueError("Gradient shape must match the policy parameters")
        self.params = self.params - self.lr * np.asarray(grad)
        if self.radius is not None:
            self.params *= self.radius / np.maximum(self.radius, np.linalg.norm(self.params))

    def update_history(self, x):
        self._observe(x, self.env)
        self.u = self.determine_action(self.params, self.x, self.w)

    def get_action(self, x):
        action = self.determine_action(self.params, np.asarray(x).reshape(self.n, 1), self.w)
        return action.reshape(self.m) if np.ndim(x) == 1 else action

    def update(self, grad=None, cost=None):
        """Use an explicit gradient, a stage-cost callable, or the configured loss.

        A scalar passed by generic benchmark loops cannot supply derivatives.
        In that case differentiate the configured loss at the replayed state.
        """
        if callable(grad):
            cost, grad = grad, None
        elif grad is not None and np.ndim(grad) == 0:
            grad = None
        self.update_params(grad=grad, cost_fn=cost if callable(cost) else None)
