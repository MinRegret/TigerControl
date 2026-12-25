"""Legacy initialization API for TigerControl's Kalman filter."""

from tigercontrol.utils.filters.kalman_filter import KalmanFilter as _KalmanFilter


class KalmanFilter(_KalmanFilter):
    compatibles = set()

    def __init__(self):
        self.initialized = False

    def initialize(self, x, A, B, H, P, Q, R):
        super().__init__(x, A, B, H, P, Q, R)
        self.initialized = True

    def help(self):
        print(_KalmanFilter.__doc__)
