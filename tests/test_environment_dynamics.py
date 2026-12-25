"""Model equations, derivative conventions and observation timing."""

from jax.experimental import enable_x64
import numpy as np
from numpy.testing import assert_allclose
import pytest

from tigercontrol.environments import CartPole, DoublePendulum, LDS, Pendulum, Quadcopter
from tigercontrol.environments.pendulum import angle_normalize


@pytest.mark.parametrize('model, x, u', [
    (LDS, [.2, -.3, .7], [-.3, .2]),
    (CartPole, [.4, -.1, .2, .3], [-.6]),
    (Pendulum, [.3, .5], [.2]),
    (DoublePendulum, [-.2, .4, .1, -.3], [.6]),
    (Quadcopter, [1., -2., 4., .1, -.2, .5, .2, .4, -.1, .1, .6, -.3],
     [3200., 3600., 2800., 3000.]),
])
def test_transition_jacobian_by_finite_differences(model, x, u):
    # Test away from angle cuts, actuator limits and ground contact.
    with enable_x64():
        env = model()
        z = np.r_[x, u]
        step = np.maximum(1., abs(z)) * 1e-5

        def evaluate(point):
            return np.asarray(env.get_dynamics()(point[:env.n], point[env.n:]))

        finite = np.column_stack([(evaluate(z + dz) - evaluate(z - dz)) / (2 * h)
                                  for dz, h in zip(np.diag(step), step)])
        jacobian = env.get_dynamics_jacobian()(np.array(x), np.array(u))
        assert_allclose(jacobian, finite, atol=1e-9, rtol=1e-7)


def test_cartpole_force_balance_and_saturation():
    env = CartPole()
    x = np.array([.3, -.7, .4, .5])
    # Solve the coupled cart and rod equations directly with F = +10 N.
    _, velocity, theta, speed = x
    mass_matrix = [[1.1, .05 * np.cos(theta)], [.05 * np.cos(theta), .1 / 3]]
    forces = [10. + .05 * np.sin(theta) * speed**2, .05 * 9.8 * np.sin(theta)]
    a, alpha = np.linalg.solve(mass_matrix, forces)
    expected = x + env.tau * np.array([velocity, a, speed, alpha])
    assert_allclose(env.get_dynamics()(x, 2.), expected, atol=1e-7)
    assert_allclose(env.get_dynamics_jacobian()(x, 2.)[:, -1], 0.)
    assert_allclose(env.get_loss_hessian()(x, .5), np.diag([.4, .1, 2., .1, .1]))


def test_pendulum_uniform_rod_and_stage_cost():
    env = Pendulum()
    env.state = np.array([.4, .6])
    x, cost, done = env.step(.2)
    assert_allclose(x, [.4 + .05 * .6, .6 + .05 * (15 * np.sin(.4) + 3 * .2)], atol=1e-7)
    assert_allclose(cost, .4**2 + .1 * .2**2, atol=1e-7)
    assert not done
    assert_allclose(angle_normalize(10 * np.pi + .4), .4, atol=2e-6)
    assert_allclose(env.get_dynamics()([0., 0.], 0.), [0., 0.], atol=1e-7)


def test_double_pendulum_matches_mass_matrix_rk4():
    env = DoublePendulum()
    x = np.array([.7, -.4, -.5, .8])
    torque = .6

    def rhs(state):
        # Acrobot "book" equations in matrix form with the published constants.
        a, b, p, q = state
        off_diagonal = 1.25 + .5 * np.cos(b)
        mass = [[3.5 + np.cos(b), off_diagonal], [off_diagonal, 1.25]]
        gravity = 9.8 * np.array([1.5 * np.sin(a) + .5 * np.sin(a + b), .5 * np.sin(a + b)])
        coriolis = .5 * np.sin(b) * np.array([-q**2 - 2 * p * q, p**2])
        return np.r_[p, q, np.linalg.solve(mass, [0., torque] - gravity - coriolis)]

    dt = env.dt
    k1 = rhs(x)
    k2 = rhs(x + dt * k1 / 2)
    k3 = rhs(x + dt * k2 / 2)
    k4 = rhs(x + dt * k3)
    expected = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert_allclose(env.get_dynamics()(x, torque), expected, atol=2e-7)
    env.state = np.array([np.pi, 0., 0., 0.])
    _, reward, done, info = env.step(0.)
    assert done and reward == 0. and info == {}


def test_quadcopter_free_fall_hover_contact_and_rotor_torque():
    env = Quadcopter()
    x = env.reset()
    f = env.get_dynamics()
    assert_allclose(f(x, np.zeros(4))[5], -9.81 * env.dt)
    rpm = np.sqrt(env.weight * env.g / (4 * env.thrust_coefficient))
    assert_allclose(f(x, np.full(4, rpm)), x, atol=1e-7)
    falling = x.at[2].set(.001).at[5].set(-.5)
    assert_allclose(f(falling, np.zeros(4))[[2, 5],], 0.)
    one_rotor = f(x, [rpm, 0., 0., 0.])
    expected = env.dt * (env.weight * env.g / 4) * np.array([env.L, 0., env.b]) / np.diag(env.I)
    assert_allclose(one_rotor[9:], expected, rtol=1e-6)


def test_quadcopter_body_rates_are_not_euler_rates():
    env = Quadcopter()
    x = np.array([0., 0., 5., 0., 0., 0., .3, .4, -.1, .2, .3, -.45])
    roll, pitch = x[6:8]
    euler_to_body = np.array([
        [1., 0., -np.sin(pitch)],
        [0., np.cos(roll), np.cos(pitch) * np.sin(roll)],
        [0., -np.sin(roll), np.cos(pitch) * np.cos(roll)],
    ])
    omega = x[9:]
    euler_dot = (env.get_dynamics()(x, np.zeros(4))[6:9] - x[6:9]) / env.dt
    assert_allclose(euler_to_body @ euler_dot, omega, atol=5e-6)


def test_lds_exact_matrices_and_reset():
    A = np.array([[.2, -.3], [0., .4]])
    B = np.zeros((2, 1))
    x0 = np.array([2., 3.])
    env = LDS(n=2, m=1, system_params={'A': A, 'B': B}, initial_state=x0)
    assert_allclose(env.step([[10.]]), A @ x0)
    assert_allclose(env.get_dynamics_jacobian()(x0, 0.), np.hstack([A, B]))
    assert_allclose(env.reset(), x0)
    assert env.T == 0


def test_lds_partial_observation_noise_and_feedthrough():
    def noise(n, x, u, w, t):
        return w + t, .25

    params = {'A': np.eye(2), 'B': [[1.], [0.]], 'C': [[2., -1.]], 'D': [[.5]]}
    env = LDS(n=2, m=1, partially_observable=True, system_params=params, initial_state=[2., 1.],
              noise_distribution=noise, noise_magnitude=2.)
    assert_allclose(env.reset(), [3.5])
    assert_allclose(env.step(2.), [10.5])
    assert_allclose(env.hidden(), [6., 3.])
    assert_allclose(env.step(0.), [15.5])
    assert_allclose(env.hidden(), [12., 9.])
    assert_allclose(env.reset(), [3.5])
    assert_allclose(env.prev_noise, [0., 0.])


def test_lds_legacy_noise_callbacks_and_initialize():
    env = LDS(n=1, m=1, initial_state=[0.], noise_distribution=lambda: .5)
    assert_allclose(env.step(0.), [.5])
    x0 = env.initialize(1, 1, A=[[.5]], B=[[2.]], initial_state=[[1.]],
                        noise_distribution=lambda x, u: x + u)
    assert_allclose(x0, [1.])
    assert_allclose(env.step([2.]), [7.5])


def test_rollout_stateful_controller_and_mixed_cost_derivatives():
    env = LDS(n=1, m=1, initial_state=[1.], system_params={'A': [[1.]], 'B': [[1.]]},
              loss=lambda x, u: (x[0] + 2 * u[0])**2)
    actions = iter((.5, .25, -.5))
    result = env.rollout(lambda x: next(actions), 3, dynamics_grad=True,
                         loss_grad=True, loss_hessian=True)
    assert_allclose(result['x'], [[1.], [1.5], [1.75]])
    assert_allclose(result['u'], [[.5], [.25], [-.5]])
    assert_allclose(result['dynamics_grad'], np.ones((3, 1, 2)))
    assert_allclose(result['loss_grad'], [[4., 8.], [4., 8.], [1.5, 3.]])
    assert_allclose(result['loss_hessian'], [[[2., 4.], [4., 8.]]] * 3)
    assert_allclose(env.get_state(), [1.])
    assert env.T == 0
    assert env.rollout(lambda x: 0., 0)['x'].shape == (0, 1)


@pytest.mark.parametrize('model', [CartPole, Pendulum, DoublePendulum, Quadcopter])
def test_render_rgb_array(model):
    env = model()
    env.reset()
    pixels = env.render('rgb_array')
    assert pixels.ndim == 3 and pixels.shape[-1] == 3
    assert pixels.dtype == np.uint8 and pixels.min() < pixels.max()
    env.close()
    assert env.viewer is None
