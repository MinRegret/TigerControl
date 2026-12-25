"""Iterative linear quadratic regulation (Li & Todorov, 2004)."""

import jax
import jax.numpy as np

from tigercontrol.controllers.core import Controller, quad_loss


class ILQR(Controller):
    """Optimize the sum of T stage costs, with zero terminal cost.

    The backward pass uses first derivatives of the dynamics and a quadratic
    expansion of the loss. The forward pass uses the nonlinear dynamics.
    Neither pass steps or resets the environment. Without a supplied or
    environment loss, the stage cost is the sum of squared states and inputs.
    """

    class OpenLoopController(Controller):
        def __init__(self, u_old, x_old, K, k):
            self.u_old, self.x_old = np.asarray(u_old), np.asarray(x_old)
            self.K, self.k = np.asarray(K), np.asarray(k)
            self.t = 0

        def get_action(self, x):
            t = self.t
            if t >= len(self.u_old):
                raise IndexError("End of planned trajectory")
            self.t += 1
            dx = np.asarray(x).reshape(self.x_old[t].shape) - self.x_old[t]
            return self.u_old[t] + self.K[t] @ dx + self.k[t]

    def __init__(self, env, max_iterations=50, lamb=1., threshold=1e-5, loss=None):
        if max_iterations < 0 or lamb < 0:
            raise ValueError("max_iterations and lamb must be nonnegative")
        self.env = env
        self.dim_x, self.dim_u = env.get_state_dim(), env.get_action_dim()
        self.max_iterations, self.lamb, self.threshold = max_iterations, lamb, threshold
        self.L = env.get_loss() if loss is None else loss
        if self.L is None:
            self.L = quad_loss
        dyn = env.get_dynamics()
        n, m = self.dim_x, self.dim_u

        def stage(z):
            return np.asarray(self.L(z[:n], z[n:])).reshape(())

        # Differentiate the same function used for accepting steps. In
        # particular the optional loss overrides the environment derivatives.
        jacobian = jax.jacrev(lambda z: dyn(z[:n], z[n:]).reshape(n))
        gradient = jax.grad(stage)
        hessian = jax.hessian(stage)
        self._derivatives = jax.jit(jax.vmap(lambda z: (jacobian(z), hessian(z), gradient(z))))
        self._total = jax.jit(lambda z: np.sum(jax.vmap(stage)(z)))

        @jax.jit
        def forward(x0, x_old, u_old, K, k, alpha):
            def step(x, data):
                x_ref, u_ref, gain, increment = data
                u = u_ref + gain @ (x - x_ref) + alpha * increment
                return dyn(x, u).reshape(n), (x, u)
            # Time-dependent gains must be scan inputs. A Python counter
            # inside a traced get_action would otherwise stay at zero.
            _, trajectory = jax.lax.scan(step, x0, (x_old, u_old, K, k))
            return trajectory

        self._forward = forward

        def lqr_iteration(F, C, c, V, v, damping):
            Q = C + F.T @ V @ F
            q = c + F.T @ v
            Qxx, Qux, Quu = Q[:n, :n], Q[n:, :n], Q[n:, n:]
            qx, qu = q[:n], q[n:]
            values, vectors = np.linalg.eigh(Quu)
            regularized = np.maximum(np.maximum(values, 0.) + damping,
                                     np.finfo(values.dtype).eps)
            inverse = (vectors / regularized) @ vectors.T
            K, k = -inverse @ Qux, -inverse @ qu
            V = Qxx + Qux.T @ K + K.T @ Qux + K.T @ Quu @ K
            v = qx + Qux.T @ k + K.T @ qu + K.T @ Quu @ k
            return K, k, (V + V.T) / 2, v

        self._lqr_iteration = jax.jit(lqr_iteration)

        @jax.jit
        def backward(F, C, c, damping):
            def step(carry, data):
                K, k, V, v = lqr_iteration(*data, *carry, damping)
                return (V, v), (K, k)
            terminal = (np.zeros((n, n), dtype=C.dtype), np.zeros(n, dtype=c.dtype))
            _, gains = jax.lax.scan(step, terminal, (F, C, c), reverse=True)
            return gains

        self._backward = backward

    def total_cost(self, x, u):
        return self._total(np.concatenate((np.asarray(x), np.asarray(u)), axis=1))

    def _linearization(self, T, x, u):
        return self._derivatives(np.concatenate((np.asarray(x)[:T], np.asarray(u)[:T]), axis=1))

    def _form_next_controller(self, transcript):
        K, k = self._backward(transcript['dynamics_grad'], transcript['loss_hessian'],
                              transcript['loss_grad'], self.lamb)
        return self.OpenLoopController(transcript['u'], transcript['x'], K, k)

    def plan(self, x_0, T):
        """Plan T actions from x_0, retaining only cost-decreasing steps."""
        if T < 1:
            raise ValueError("T must be positive")
        n, m = self.dim_x, self.dim_u
        x0 = np.asarray(x_0).reshape(n) * 1.
        zeros = lambda *shape: np.zeros(shape, dtype=x0.dtype)
        x, u = self._forward(x0, zeros(T, n), zeros(T, m), zeros(T, m, n),
                             zeros(T, m), 1.)
        cost = float(self.total_cost(x, u))
        damping = self.lamb
        for _ in range(self.max_iterations):
            derivatives = self._linearization(T, x, u)
            K, k = self._backward(*derivatives, damping)
            if float(np.linalg.norm(k)) <= np.finfo(k.dtype).eps:
                break
            for alpha in (1., .5, .25, .125, .0625, .03125):
                x_new, u_new = self._forward(x0, x, u, K, k, alpha)
                new_cost = float(self.total_cost(x_new, u_new))
                if new_cost < cost:
                    reduction = (cost - new_cost) / max(abs(cost), 1e-12)
                    x, u, cost = x_new, u_new, new_cost
                    damping *= .5
                    if self.threshold and reduction < self.threshold:
                        return u
                    break
            else:
                damping = max(1e-6, 2. * damping)
        return u

    def rollout(self, controller, T, dynamics_grad=False, loss_grad=False,
                loss_hessian=False, x_0=None):
        """Evaluate a controller and optionally return derivative arrays."""
        x = self.env.get_state() if x_0 is None else x_0
        x = np.asarray(x).reshape(self.dim_x)
        dyn = self.env.get_dynamics()
        states, actions = [], []
        for _ in range(T):
            u = np.asarray(controller.get_action(x)).reshape(self.dim_u)
            states.append(x)
            actions.append(u)
            x = dyn(x, u).reshape(self.dim_x)
        transcript = {'x': np.stack(states), 'u': np.stack(actions)}
        if dynamics_grad or loss_grad or loss_hessian:
            F, C, c = self._linearization(T, states, actions)
            if dynamics_grad:
                transcript['dynamics_grad'] = F
            if loss_grad:
                transcript['loss_grad'] = c
            if loss_hessian:
                transcript['loss_hessian'] = C
        return transcript

    def update(self, cost=None):
        """Replanning is done explicitly with plan()."""

    def __str__(self):
        return "<iLQR Method>"
