import numpy as np
import pytest
import torch
from experiments.exp2_cartpole_continuous import model_values
from experiments.exp8_cartpole_lqr import planner_values, rollout
from src.envs.cartpole_continuous import CartPoleDynamics, CartPoleCompetentAgent
from src.models.ensemble_dynamics import MLPEnsembleDynamics
from src.planning.lqr import make_lqr_agent


@pytest.fixture
def ensemble():
    torch.manual_seed(0)
    return MLPEnsembleDynamics(num_models=5, hidden_dim=16)


@pytest.mark.parametrize('make_agent', [CartPoleCompetentAgent, make_lqr_agent])
def test_planner_reduces_to_truth_and_to_the_learned_model(ensemble, make_agent):
    agent = make_agent(CartPoleDynamics())
    for state in [np.array([.05, -.1, .02, .1]), np.array([-.3, .4, -.05, .2])]:
        np.testing.assert_array_equal(planner_values(agent, ensemble, state, 0),
                                      agent.get_action_values(state))
        np.testing.assert_array_equal(planner_values(agent, ensemble, state, 1),
                                      model_values(ensemble, agent, state)[0])


def _score(agent, predicted):
    done = abs(predicted[0]) > 2.4 or abs(predicted[2]) > 12 * np.pi / 180
    return 1. if done else 1. + agent.gamma * agent.evaluate_v(predicted)


def test_scaled_planner_moves_the_prediction_along_its_own_error(ensemble):
    agent = make_lqr_agent(CartPoleDynamics())
    state, scale = np.array([.1, 0., .01, -.05]), 3.
    seen = planner_values(agent, ensemble, state, scale)
    for action in (0, 1):
        true_next = agent.dynamics.step(state, action)[0]
        learned = ensemble.predict(state, action)[0]
        assert seen[action] == pytest.approx(_score(agent, true_next + scale * (learned - true_next)))


class _Stub:
    """A world model that is the true dynamics plus a fixed offset."""
    def __init__(self, dyn, offset):
        self.dyn, self.offset = dyn, np.asarray(offset, float)

    def predict(self, state, action):
        return self.dyn.step(state, action)[0] + self.offset, np.zeros(4)


def test_constant_bias_is_scaled_exactly():
    dyn = CartPoleDynamics()
    agent, bias = make_lqr_agent(dyn), np.array([.001, -.002, .0005, .001])
    stub = _Stub(dyn, bias)
    state = np.array([.02, .1, -.01, .05])
    for scale in (1, 3, 10, 100):
        seen = planner_values(agent, stub, state, scale)
        for action in (0, 1):
            expected = _score(agent, dyn.step(state, action)[0] + scale * bias)
            assert seen[action] == pytest.approx(expected)


def test_an_exact_model_never_differs_at_any_scale():
    import gymnasium as gym
    dyn = CartPoleDynamics()
    agent, oracle = make_lqr_agent(dyn), _Stub(dyn, np.zeros(4))
    env = gym.make('CartPole-v1')
    base = rollout(env, agent, oracle, seed=22, episode=3, scale=0)
    for scale in (1, 10, 1000):
        result = rollout(env, agent, oracle, seed=22, episode=3, scale=scale)
        assert result['flips'] == 0
        assert result['return_value'] == base['return_value']
    env.close()


def test_safety_scale_follows_the_declared_rule():
    import importlib.util
    from pathlib import Path
    from experiments.common import SEEDS
    from experiments.exp8_cartpole_lqr import SCALES
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_results.py'
    spec = importlib.util.spec_from_file_location('analyze_results', path)
    analyze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyze)
    rows = []
    for controller in ('lqr', 'handset'):
        for i, seed in enumerate(SEEDS):
            for scale in SCALES:
                # Full return up to 10; at 30 the lower bound falls below 95%.
                ret = 500. if scale <= 10 else 500. - scale - 20 * (i % 3)
                rows.append(dict(controller=controller, seed=str(seed), episode='0',
                                 error_scale=str(scale), return_value=str(ret), steps=str(int(ret)),
                                 flips='0' if scale == 0 else '1',
                                 flip_margin_rank='nan' if scale == 0 else '5.0'))
    assert analyze.lqr_extras(rows)['k95'] == 10


def test_rollout_with_true_dynamics_never_disagrees(ensemble):
    import gymnasium as gym
    env = gym.make('CartPole-v1')
    result = rollout(env, make_lqr_agent(CartPoleDynamics()), ensemble, seed=11, episode=0, scale=0)
    env.close()
    assert result['flips'] == 0 and result['first_flip_step'] == -1
    assert result['steps'] == result['return_value'] == 500
