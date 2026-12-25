"""Rigid-body model based on Andrew Gibiansky's Quadcopter Dynamics,
Simulation, and Control.
"""

import jax.numpy as np

from tigercontrol.environments import Environment
from tigercontrol.environments.core import angle_normalize


class Quadcopter(Environment):
    """Euler-integrated quadcopter with rotor speed commands in RPM.

    State is world position and velocity, roll/pitch/yaw, and body angular
    velocity (p, q, r). The ZYX Euler chart is singular at pitch ±pi/2.
    The motor positions in body coordinates are +y, -x, -y, +x, respectively.
    """

    metadata = {'render.modes': ['human', 'rgb_array'], 'video.frames_per_second': 100}

    def __init__(self, loss=None):
        super().__init__()
        self.g = 9.81  # m/s²
        self.b = 0.0245  # reaction torque per unit thrust
        self.weight = 1.2  # mass in kg, retaining the historical attribute name
        self.L = 0.3  # arm length in meters
        self.prop_dia = 10.
        self.prop_pitch = 4.5
        self.map_width = 4.
        self.map_height = 8.
        self.dt = 0.01
        # Retain the original model's diagonal inertia parameters.
        body_radius = 0.1
        body_inertia = 2 * self.weight * body_radius**2 / 5
        ixx = body_inertia + 2 * self.weight * self.L**2
        izz = body_inertia + 4 * self.weight * self.L**2
        moments = np.array([ixx, ixx, izz])
        self.I = np.diag(moments)
        self.invI = np.diag(1. / moments)
        self.thrust_coefficient = 4.392e-8 * 4.23e-4 * self.prop_dia**3.5 * self.prop_pitch**0.5

        def dynamics(s, a):
            thrusts = self.thrust_coefficient * np.square(a)
            result = s + self.dt * self._state_dot(s, thrusts)
            result = result.at[6:9].set(angle_normalize(result[6:9]))
            # Inelastic contact with the ground stops downward motion.
            vz = np.where(result[2] <= 0., np.maximum(0., result[5]), result[5])
            return result.at[2].set(np.maximum(0., result[2])).at[5].set(vz)

        self._configure(12, 4, dynamics, loss)

    def reset(self):
        self.state = np.concatenate((np.array([-3., -3., 7.]), np.zeros(9)))
        return self.state

    def step(self, motor_action):
        self.state = self._dynamics(self.state, motor_action)
        return self.state

    def _rotation_matrix(self, angles):
        cr, cp, cy = np.cos(angles)
        sr, sp, sy = np.sin(angles)
        R_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        R_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        R_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        return R_z @ R_y @ R_x

    def _state_dot(self, s, thrusts):
        t1, t2, t3, t4 = thrusts
        rotation = self._rotation_matrix(s[6:9])
        acceleration = rotation[:, 2] * np.sum(thrusts) / self.weight - np.array([0., 0., self.g])

        # Convert body angular velocity to Euler angle derivatives.
        roll, pitch = s[6:8]
        omega = s[9:12]
        p, q, r = omega
        yaw_dot = (q * np.sin(roll) + r * np.cos(roll)) / np.cos(pitch)
        angle_dot = np.array([p + np.sin(pitch) * yaw_dot,
                              q * np.cos(roll) - r * np.sin(roll), yaw_dot])
        tau = np.array([self.L * (t1 - t3), self.L * (t2 - t4), self.b * (t1 - t2 + t3 - t4)])
        omega_dot = self.invI @ (tau - np.cross(omega, self.I @ omega))
        return np.concatenate((s[3:6], acceleration, angle_dot, omega_dot))

    def render(self, mode='human'):
        def draw(ax, state):
            ax.set(xlim=(-self.map_width, self.map_width), ylim=(-self.map_width, self.map_width),
                   zlim=(0, self.map_height), xlabel='X', ylabel='Y', zlabel='Z')
            rotation = self._rotation_matrix(state[6:9])
            for axis, color in enumerate(('tab:blue', 'tab:red')):
                offset = self.L * rotation[:, axis]
                ends = np.stack((state[:3] - offset, state[:3] + offset))
                ax.plot(*ends.T, 'o-', color=color, linewidth=3)

        return self._render_frame(mode, draw, projection='3d')
