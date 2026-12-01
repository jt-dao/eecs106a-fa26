"""HW10: UR5 dynamics and torque control.

Use the provided SymPy forward_kinematics and adjoint helpers below.
"""

import numpy as np
import sympy as sp

from support.symbolic_kinematics import adjoint, forward_kinematics


def link_jacobian(theta, twists, home_pose, link_number):
    """Return the body Jacobian of a link's center-of-mass frame.

    Args:
        theta: Six SymPy joint angle symbols, in radians.
        twists: SymPy (6, 6) matrix of home joint twists in the base frame.
        home_pose: SymPy (4, 4) home pose of this link's center of mass.
        link_number: Link number from 1 to 6, counted from the base.

    Returns:
        SymPy (6, 6) matrix.
    """
    jac = sp.zeros(6, 6)
    for j in range(link_number):
        # Earlier joint transforms cancel when mapping this twist to the body.
        remaining = sp.eye(4)
        for k in range(j + 1, link_number):
            joint_pose = forward_kinematics(twists[:, k:k + 1], theta[k:k + 1])
            remaining = sp.Matrix(np.matmul(remaining, joint_pose))
        pose = sp.Matrix(np.matmul(remaining, home_pose))
        R = pose[:3, :3]
        p = pose[:3, 3]
        inverse_pose = R.transpose().row_join(-sp.Matrix(np.matmul(R.transpose(), p)))
        inverse_pose = inverse_pose.col_join(sp.Matrix([[0, 0, 0, 1]]))
        jac[:, j] = sp.Matrix(np.matmul(adjoint(inverse_pose), twists[:, j]))
    return jac


def inertia_matrix(theta, twists, home_poses, link_inertias):
    """Build the symbolic joint-space inertia matrix M(theta).

    Args:
        theta: Sequence of six SymPy joint angle symbols, in radians.
        twists: SymPy (6, 6) matrix of home joint twists in the base frame.
        home_poses: Six SymPy (4, 4) center-of-mass home poses.
        link_inertias: Six SymPy (6, 6) inertias.

    Returns:
        SymPy matrix (6, 6).
        Use link_jacobian to get each link's body Jacobian.
    """
    m = sp.zeros(6, 6)
    for i in range(len(home_poses)):
        home_pose = home_poses[i]
        inertia = link_inertias[i]
        j = link_jacobian(theta, twists, home_pose, i + 1)
        m += sp.Matrix(np.matmul(np.matmul(j.transpose(), inertia), j))
    return m


def coriolis_matrix(M, q, qd):
    """Build the symbolic Coriolis and centripetal matrix.

    Args:
        M: SymPy mass matrix (6, 6), expressed in q.
        q: Six SymPy symbols for joint positions in radians.
        qd: Six SymPy symbols for joint velocities in rad/s.

    Returns:
        SymPy matrix C (6, 6), using the Christoffel formula.


    Hint, use M.diff(angle) to take the partial derivative of M
    with respect to a specific angle with sympy.
    """
    derivatives = []
    for k in range(6):
        derivatives.append(M.diff(q[k]))
    c = sp.zeros(6, 6)
    for i in range(6):
        for j in range(6):
            for k in range(6):
                c[i, j] += (derivatives[k][i, j] + derivatives[j][i, k] - derivatives[i][j, k]) * qd[k] / 2
    return c


def gravity_vector(theta, twists, home_poses, link_inertias, gravity):
    """Build the symbolic gravity compensation torque G(theta).

    Args:
        theta: Sequence of six SymPy joint angle symbols, in radians.
        twists: SymPy (6, 6) matrix of home joint twists in the base frame.
        home_poses: Six SymPy (4, 4) center-of-mass home poses.
        link_inertias: Six SymPy (6, 6) generalized inertias in the COM frames.
        gravity: SymPy (3, 1) base-frame gravity vector, in m/s^2.

    Returns:
        SymPy column (6, 1) of gravity compensation torques in N m.
    """
    g = sp.zeros(6, 1)
    for i in range(len(home_poses)):
        home_pose = home_poses[i]
        inertia = link_inertias[i]
        pose = sp.Matrix(np.matmul(forward_kinematics(twists[:, :i + 1], theta[:i + 1]), home_pose))
        acceleration = sp.Matrix(np.matmul(pose[:3, :3].transpose(), gravity)).col_join(sp.zeros(3, 1))
        jac = link_jacobian(theta, twists, home_pose, i + 1)
        g -= sp.Matrix(np.matmul(np.matmul(jac.transpose(), inertia), acceleration))
    return g


def forward_dynamics(q, qd, tau, dynamics):
    """Return joint acceleration (6,) in rad/s^2 for the supplied plant.

    q, qd and tau are NumPy arrays (6,) in radians, rad/s and N m.
    dynamics(q, qd) returns M (6, 6), C (6, 6) and G (6,).
    """
    m, c, g = dynamics(q, qd)
    return np.linalg.solve(m, tau - np.matmul(c, qd) - g)


def integrate_step(q, qd, tau, dt, dynamics):
    """Advance one forward Euler step.

    q, qd and tau are NumPy arrays (6,) in radians, rad/s and N m.
    dt is the timestep in seconds, and dynamics is the plant callable.
    Return (q_next, qd_next), two arrays (6,) in radians and rad/s.
    Both increments are evaluated at the input state.
    """
    qdd = forward_dynamics(q, qd, tau, dynamics)
    return q + dt * qd, qd + dt * qdd


def computed_torque(q, qd, q_ref, qd_ref, qdd_ref, kp, kd, dynamics):
    """Compute joint torques with feedback in acceleration units.

    Args:
        q, qd: Measured NumPy arrays (6,) in radians and rad/s.
        q_ref, qd_ref, qdd_ref: Desired NumPy arrays (6,) in radians,
            rad/s, and rad/s^2.
        kp, kd: NumPy arrays (6,) of per-joint gains in 1/s^2 and 1/s.
        dynamics: Nominal model function callable as described in forward_dynamics.
            Can be called as dynamics(q, qd)

    Returns:
        NumPy array (6,) of joint torques in N m.
    """
    m, c, g = dynamics(q, qd)
    e, ed = q_ref - q, qd_ref - qd
    return np.matmul(m, (qdd_ref + kp * e + kd * ed)) + np.matmul(c, qd) + g


def augmented_pd(q, qd, q_ref, qd_ref, qdd_ref, kp, kd, dynamics):
    """Add PD torque to the dynamics feedforward term.

    Args:
        q, qd: Measured NumPy arrays (6,) in radians and rad/s.
        q_ref, qd_ref, qdd_ref: Desired NumPy arrays (6,) in radians,
            rad/s, and rad/s^2.
        kp, kd: NumPy arrays (6,) of per-joint gains in N m/rad and
            N m s/rad.
        dynamics: Nominal model callable function as described in forward_dynamics.
            Can be called as dynamics(q, qd)

    Returns:
        NumPy array (6,) of joint torques in N m.
    """
    m, c, g = dynamics(q, qd)
    e, ed = q_ref - q, qd_ref - qd
    return np.matmul(m, qdd_ref) + np.matmul(c, qd_ref) + g + kp * e + kd * ed
