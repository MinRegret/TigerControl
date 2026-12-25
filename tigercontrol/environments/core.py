"""Common interface for differentiable control environments."""

import jax
import jax.numpy as jnp


def angle_normalize(angle):
    """Wrap an angle in radians to [-pi, pi], including multiple revolutions."""
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


class Environment:
    def __init__(self):
        self.initialized = False
        self.n = self.m = None
        self._dynamics = self._dynamics_jacobian = None
        self._loss = self._loss_grad = self._loss_hessian = None
        self._terminal_loss = self._state = self.viewer = None

    def _configure(self, n, m, dynamics, loss=None):
        """Use the joint coordinate order [x, u] for all derivatives.

        The linearization in Hazan's control text (ch. 4) is [df/dx, df/du].
        Differentiate the same transition used in step, with no sampled noise.
        """
        self.n, self.m = n, m
        self.observation_space, self.action_space = (n,), (m,)

        def flat(function):
            def evaluate(x, u):
                x = jnp.asarray(x).reshape(n)
                u = jnp.asarray(u).reshape(m)
                return function(x, u)
            return jax.jit(evaluate)

        def derivative(function, transform):
            # Differentiate with respect to a single vector so mixed partials
            # and the blocks for single-input systems retain their dimensions.
            evaluate = transform(lambda z: function(z[:n], z[n:]))
            return flat(lambda x, u: evaluate(jnp.concatenate((x, u)) * 1.0))

        self._dynamics = flat(dynamics)
        self._dynamics_jacobian = derivative(dynamics, jax.jacfwd)
        if loss is not None:
            def scalar_loss(x, u):
                return jnp.asarray(loss(x, u)).reshape(())

            self._loss = flat(scalar_loss)
            self._loss_grad = derivative(scalar_loss, jax.grad)
            self._loss_hessian = derivative(scalar_loss, jax.hessian)
        self.initialized = True

    def reset(self):
        """Reset to time zero and return the initial observation."""
        raise NotImplementedError

    def step(self, action):
        """Advance the environment by one time step."""
        raise NotImplementedError

    def get_state_dim(self):
        return self.n

    def get_action_dim(self):
        return self.m

    def get_dynamics(self):
        return self._dynamics

    def get_state(self):
        return self._state

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value):
        self._state = value

    def get_dynamics_jacobian(self):
        return self._dynamics_jacobian

    def get_loss(self):
        return self._loss

    def get_loss_grad(self):
        return self._loss_grad

    def get_loss_hessian(self):
        return self._loss_hessian

    def get_terminal_loss(self):
        return self._terminal_loss

    def rollout(self, controller, T, dynamics_grad=False, loss_grad=False, loss_hessian=False):
        """Return T nominal (state, action) pairs without advancing the environment.

        The controller receives the full state before each transition. A
        stateful controller may update its own history during the rollout.
        """
        if T < 0:
            raise ValueError("T must be nonnegative")
        x = self.get_state()
        if x is None:
            raise RuntimeError("Call reset() before rollout()")
        if (loss_grad or loss_hessian) and self._loss is None:
            raise ValueError("Supply a stage loss to request loss derivatives")

        act = getattr(controller, 'get_action', controller)
        states, actions = [], []
        for _ in range(T):
            u = jnp.asarray(act(x)).reshape(self.m)
            states.append(x)
            actions.append(u)
            x = self._dynamics(x, u)

        states = jnp.stack(states) if T else jnp.empty((0, self.n))
        actions = jnp.stack(actions) if T else jnp.empty((0, self.m))
        result = {'x': states, 'u': actions}
        if dynamics_grad:
            result['dynamics_grad'] = jax.vmap(self._dynamics_jacobian)(states, actions)
        if loss_grad:
            result['loss_grad'] = jax.vmap(self._loss_grad)(states, actions)
        if loss_hessian:
            result['loss_hessian'] = jax.vmap(self._loss_hessian)(states, actions)
        return result

    def _render_frame(self, mode, draw, projection=None):
        """Load Matplotlib only for rendering. Simulation can run headlessly."""
        import matplotlib.pyplot as plt
        import numpy as np

        if mode not in ('human', 'rgb_array'):
            raise ValueError("mode must be 'human' or 'rgb_array'")
        if self.get_state() is None:
            return None
        if self.viewer is None:
            self.viewer = plt.figure(figsize=(5, 5))
            self._axes = self.viewer.add_subplot(projection=projection)
        self._axes.clear()
        if projection is None:
            self._axes.set_aspect('equal')
            self._axes.set_axis_off()
        draw(self._axes, np.asarray(self.get_state()))
        if mode == 'rgb_array':
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            canvas = self.viewer.canvas
            try:
                pixels, (w, h) = FigureCanvasAgg(self.viewer).print_to_buffer()
                return np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
            finally:
                self.viewer.set_canvas(canvas)
        self.viewer.canvas.draw()
        plt.show(block=False)
        self.viewer.canvas.flush_events()

    def close(self):
        if self.viewer is not None:
            import matplotlib.pyplot as plt
            plt.close(self.viewer)
            self.viewer = self._axes = None

    def __str__(self):
        return '<{} instance>'.format(type(self).__name__)

    def __repr__(self):
        return self.__str__()
