import numpy as np
import pytest
from src.envs.cartpole_continuous import CartPoleDynamics, CartPoleCompetentAgent
from src.planning.lqr import (HANDSET_SCORE, linearize_cartpole, lqr_score_matrix,
                              make_lqr_agent)


def _numeric_linearization(dyn, eps=1e-6):
    """Finite differences of the Euler step at the upright equilibrium.

    The step is affine in the force, so the mean of the two pushes is the
    zero-force step and their half difference is the input column.
    """
    def zero_force(s):
        return .5 * (dyn.step(s, 1)[0] + dyn.step(s, 0)[0])
    origin = np.zeros(4)
    A = np.column_stack([(zero_force(origin + eps * e) - zero_force(origin - eps * e)) / (2 * eps)
                         for e in np.eye(4)])
    B = ((dyn.step(origin, 1)[0] - dyn.step(origin, 0)[0]) / (2 * dyn.force_mag))[:, None]
    return A, B


def test_linearization_matches_the_simulator():
    dyn = CartPoleDynamics()
    A, B = linearize_cartpole(dyn)
    A_num, B_num = _numeric_linearization(dyn)
    np.testing.assert_allclose(A, A_num, atol=1e-6)
    np.testing.assert_allclose(B, B_num, atol=1e-9)


def test_riccati_score_matrix_is_a_stabilising_cost_to_go():
    dyn = CartPoleDynamics()
    P = lqr_score_matrix(dyn)
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(P) > 0)
    # Scaled so the pole-angle weight equals the hand-set one.
    assert P[2, 2] == pytest.approx(HANDSET_SCORE[2, 2])
    A, B = linearize_cartpole(dyn)
    R = np.array([[1 / dyn.force_mag ** 2]])
    raw = lqr_score_matrix(dyn, normalise=False)
    gain = np.linalg.solve(R + B.T @ raw @ B, B.T @ raw @ A)
    assert np.max(np.abs(np.linalg.eigvals(A - B @ gain))) < 1


def test_riccati_matrix_solves_the_declared_problem():
    # State cost D and force cost 1/F^2 are part of the design; a wrong Q or R
    # would still stabilise, so check the Riccati equation itself.
    dyn = CartPoleDynamics()
    A, B = linearize_cartpole(dyn)
    Q, R = HANDSET_SCORE, np.array([[1 / dyn.force_mag ** 2]])
    P = lqr_score_matrix(dyn, normalise=False)
    rhs = A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) + Q
    assert np.max(np.abs(rhs - P)) < 1e-8 * np.max(np.abs(P))


def test_lqr_agent_keeps_the_thesis_controller_structure():
    dyn = CartPoleDynamics()
    agent = make_lqr_agent(dyn)
    handset = CartPoleCompetentAgent(dyn)
    assert isinstance(agent, CartPoleCompetentAgent)
    assert agent.gamma == handset.gamma
    np.testing.assert_allclose(handset.P, HANDSET_SCORE)
    state = np.array([.05, -.1, .03, .2])
    values = agent.get_action_values(state)
    expected = [1. + agent.gamma * 50. / (1. + dyn.step(state, a)[0] @ agent.P @ dyn.step(state, a)[0])
                for a in (0, 1)]
    np.testing.assert_allclose(values, expected)


def test_lqr_controller_balances_where_the_handset_one_falls():
    import gymnasium as gym
    dyn = CartPoleDynamics()
    env = gym.make('CartPole-v1')
    lengths = {}
    for name, agent in [('lqr', make_lqr_agent(dyn)), ('handset', CartPoleCompetentAgent(dyn))]:
        s, _ = env.reset(seed=11500)
        for step in range(500):
            s, _, term, trunc, _ = env.step(agent.select_action(s))
            if term or trunc:
                break
        lengths[name] = step + 1
    env.close()
    assert lengths['lqr'] == 500
    assert lengths['handset'] < 500
