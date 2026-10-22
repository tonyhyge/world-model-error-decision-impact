"""LQR cost-to-go as the CartPole reference score.

The hand-set reference scores a next state with W(s) = 50 / (1 + s^T D s),
D = diag(1, 0.5, 10, 1). It keeps the pole up for about 150 of 500 steps
because D looks only one step ahead. Here D stays the state cost of an
infinite-horizon LQR problem on the linearised dynamics, and the Riccati
solution replaces D inside the same score. The controller, its discount and its
one-step look-ahead are unchanged; only the matrix gains the long horizon.
"""
import numpy as np
from scipy.linalg import solve_discrete_are

from src.envs.cartpole_continuous import CartPoleCompetentAgent, CartPoleDynamics

HANDSET_SCORE = np.diag([1.0, 0.5, 10.0, 1.0])


def linearize_cartpole(dyn: CartPoleDynamics):
    """Euler-discretised linear model x' = A x + B u around the upright state."""
    total = dyn.masscart + dyn.masspole
    den = dyn.length * (4.0 / 3.0 - dyn.masspole / total)
    theta_acc_theta = dyn.gravity / den
    theta_acc_force = -1.0 / (total * den)
    x_acc_theta = -dyn.polemass_length * theta_acc_theta / total
    x_acc_force = 1.0 / total - dyn.polemass_length * theta_acc_force / total
    A = np.eye(4)
    A[0, 1] = dyn.dt
    A[2, 3] = dyn.dt
    A[1, 2] = dyn.dt * x_acc_theta
    A[3, 2] = dyn.dt * theta_acc_theta
    B = np.zeros((4, 1))
    B[1, 0] = dyn.dt * x_acc_force
    B[3, 0] = dyn.dt * theta_acc_force
    return A, B


def lqr_score_matrix(dyn: CartPoleDynamics, state_cost=HANDSET_SCORE, normalise=True):
    """Riccati cost-to-go for state cost D and force cost 1 / F_max^2.

    Pushing with the full force for one step costs one unit, the same as a
    one-metre cart offset under D. With normalise, the matrix is rescaled so
    the pole-angle weight equals the hand-set one; the decision rule does not
    depend on this scale, only the size of the score gaps does.
    """
    A, B = linearize_cartpole(dyn)
    P = solve_discrete_are(A, B, np.asarray(state_cost, float),
                           np.array([[1.0 / dyn.force_mag ** 2]]))
    P = .5 * (P + P.T)
    if normalise:
        P = P * (state_cost[2][2] / P[2, 2])
    return P


def make_lqr_agent(dyn: CartPoleDynamics = None) -> CartPoleCompetentAgent:
    """The thesis reference controller with the LQR matrix as its score."""
    dyn = dyn or CartPoleDynamics()
    agent = CartPoleCompetentAgent(dyn)
    agent.P = lqr_score_matrix(dyn)
    return agent
