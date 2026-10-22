"""
Kiểm thử các thuật toán Baseline: Q-Learning và Dyna-Q.
"""
from src.envs.gridworld_mdp import make_choice_gridworld
import numpy as np
from src.baselines.tabular_baselines import (QLearningAgent, DynaQAgent,
                                             ReplayQLearningAgent, train_agent)


def test_q_learning_and_dyna_training():
    env = make_choice_gridworld(height=3, width=3)

    q_agent = QLearningAgent(num_states=env.num_states, num_actions=env.num_actions)
    returns_q = train_agent(env, q_agent, episodes=10, max_steps_per_episode=20)
    assert len(returns_q) == 10

    dyna_agent = DynaQAgent(
        num_states=env.num_states,
        num_actions=env.num_actions,
        planning_steps=3,
        noise_level=0.1,
    )
    returns_dyna = train_agent(env, dyna_agent, episodes=10, max_steps_per_episode=20)
    assert len(returns_dyna) == 10


def test_replay_keeps_every_transition_and_matches_dyna_update_count():
    agent = ReplayQLearningAgent(2, 1, replay_steps=5, lr=0.5, gamma=0.9)
    rng = np.random.default_rng(0)
    # The same pair with two outcomes: Dyna-Q would keep only the last one.
    agent.update(0, 0, 1.0, 1, True, rng)
    agent.update(0, 0, 0.0, 1, True, rng)
    assert agent.buffer == [(0, 0, 1.0, 1, True), (0, 0, 0.0, 1, True)]
    # lr=.5 and reward 1: after n updates toward 1, Q = 1 - .5**n; one real + five replayed.
    first = ReplayQLearningAgent(2, 1, replay_steps=5, lr=0.5, gamma=0.9)
    first.update(0, 0, 1.0, 1, True, rng)
    assert np.isclose(first.Q[0, 0], 1 - 0.5 ** 6)


def test_replay_does_not_bootstrap_from_terminal():
    agent = ReplayQLearningAgent(2, 1, replay_steps=5, lr=1.0, gamma=0.9)
    agent.Q[1, 0] = 100.0
    agent.update(0, 0, 2.0, 1, True, np.random.default_rng(0))
    assert agent.Q[0, 0] == 2.0


def test_replay_without_replay_steps_is_q_learning():
    env = make_choice_gridworld(height=3, width=3)
    plain = QLearningAgent(env.num_states, env.num_actions)
    replay = ReplayQLearningAgent(env.num_states, env.num_actions, replay_steps=0)
    assert train_agent(env, plain, episodes=5) == train_agent(env, replay, episodes=5)
    assert np.array_equal(plain.Q, replay.Q)
