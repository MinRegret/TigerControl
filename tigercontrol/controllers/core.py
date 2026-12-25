"""Shared controller interface, disturbance history and surrogate losses."""

import jax.numpy as np


class Controller:
    def get_action(self, x, replan=False, horizon=None):
        raise NotImplementedError

    def update_parameters(self, **kwargs):
        return self.update(**kwargs)

    def __str__(self):
        return '<{} instance>'.format(type(self).__name__)

    def __repr__(self):
        return self.__str__()


def quad_loss(x, u, Q=None, R=None):
    x_contrib = x.T @ x if Q is None else x.T @ np.asarray(Q) @ x
    u_contrib = u.T @ u if R is None else u.T @ np.asarray(R) @ u
    return np.sum(x_contrib + u_contrib)


def dynamics(env, x, u):
    """Run nominal dynamics, preserving a vector or column state."""
    if hasattr(env, 'get_dynamics'):
        return env.get_dynamics()(x.reshape(-1), u.reshape(-1)).reshape(x.shape)
    if hasattr(env, 'dyn'):
        return env.dyn(x, u)
    return env.A @ x + env.B @ u


def policy_loss(params, determine_action, w, look_back, env, cost_fn=quad_loss,
                initial_state=None, elapsed=None):
    """Evaluate the current cost after replaying a fixed policy.

    w is ordered oldest to newest and includes the policy's memory before
    the first transition. Start truncated rollouts at zero. During startup
    use the actual initial state and skip nonexistent transitions.
    """
    y = np.zeros_like(w[-1]) if initial_state is None else initial_state
    for h in range(look_back, 0, -1):
        v = determine_action(params, y, w[:-h])
        next_y = dynamics(env, y, v) + w[-h]
        y = next_y if elapsed is None else np.where(h <= elapsed, next_y, y)
    return np.asarray(cost_fn(y, determine_action(params, y, w))).reshape(())


def action_loss(actions, w, look_back, env, cost_fn=quad_loss):
    """Cost at time t for H actions ending at u_t and H-1 transitions."""
    y = np.zeros_like(w[-1])
    for h in range(look_back, 1, -1):
        y = dynamics(env, y, actions[-h]) + w[1-h]
    return np.asarray(cost_fn(y, actions[-1])).reshape(())


def update_noise(w, x, u, env, previous_x):
    """Append x_t - f(x_{t-1}, u_{t-1}) to the disturbance history."""
    residual = x - dynamics(env, previous_x, u)
    return np.concatenate((w[1:], residual.reshape(w[:1].shape)))


class DisturbanceController(Controller):
    """Common observation bookkeeping for disturbance-action policies."""

    def _init_history(self, n, m, H, HH):
        if min(H, HH) < 1:
            raise ValueError("Both history lengths must be positive")
        self.n, self.m, self.H, self.HH = n, m, H, HH
        self.w = np.zeros((H + HH, n, 1))
        self.x = self.initial_state = np.zeros((n, 1))
        self.u = np.zeros((m, 1))
        self.t = 0

    def _observe(self, x, model):
        current = np.asarray(x).reshape(self.n, 1)
        if self.t:
            self.w = update_noise(self.w, current, self.u, model, self.x)
        else:
            self.initial_state = current
        self.x = current
        self.t += 1

    def _action_shape(self, x):
        return self.u.reshape(self.m) if np.ndim(x) == 1 else self.u
