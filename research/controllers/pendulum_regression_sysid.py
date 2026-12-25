"""Episode-aware regression shared with the linear-system experiments."""

if __package__:
    from .regression_sysid import RegressionSystemID
else:
    from regression_sysid import RegressionSystemID

__all__ = ["RegressionSystemID"]


if __name__ == "__main__":

    import jax.numpy as np
    import numpy.random as random

    T = 1000
    T_0 = 1000 # system identification
    T_split = 100
    n, m = 3, 3
    #n, m = 4, 4
    x0 = np.zeros((n, 1))
    #x0 = np.zeros((n,))

    def random_matrix(shape):
        m = random.normal(size=shape)
        return m / np.linalg.norm(m, ord='nuc')

    # LDS specification
    #A, B = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]]), np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    A, B = np.identity(n), np.identity(m)
    A, B = random_matrix((n,n)), random_matrix((n,m))
    A, B = 0.9 * A, 0.9 * B

    W = np.zeros(T_0 + T)

    sysid = RegressionSystemID()
    sysid.initialize(n, m)
    x = x0
    for t in range(T_0):
        done = ((t+1) % T_split == 0)
        u = sysid.get_action(x, done)
        x = A @ x + B @ u + W[t]
    A_id, B_id = sysid.system_id()
    print("A versus A_id")
    print(A)
    print(A_id)
    print("B versus B_id")
    print(B)
    print(B_id)
    print("max diff for A, B: ", np.max(np.abs(A - A_id)), np.max(np.abs(B - B_id)))
    print("norm diff for A, B: ", np.linalg.norm(A - A_id), np.linalg.norm(B - B_id))
