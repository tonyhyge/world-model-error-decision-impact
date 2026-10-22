import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from experiments.common import SEEDS
from experiments.exp8_cartpole_lqr import SCALES, planner_values, rollout as lqr_rollout
from experiments.exp9_cartpole_start import (SHARED_COLUMNS, TILT_DEGREES, rollout, seen_values,
                                             tilted_reset)
from src.envs.cartpole_continuous import CartPoleDynamics
from src.models.ensemble_dynamics import MLPEnsembleDynamics
from src.planning.lqr import make_lqr_agent


@pytest.fixture
def ensemble():
    torch.manual_seed(0)
    return MLPEnsembleDynamics(num_models=5, hidden_dim=16)


@pytest.fixture
def env():
    env = gym.make('CartPole-v1')
    yield env
    env.close()


class _Stub:
    """A world model that is the true dynamics plus a fixed offset."""
    def __init__(self, dyn, offset):
        self.dyn, self.offset = dyn, np.asarray(offset, float)

    def predict(self, state, action):
        return self.dyn.step(state, action)[0] + self.offset, np.zeros(4)


def _same(a, b):
    return (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)) or a == b


def test_the_tilt_grid_starts_at_experiment_8():
    assert TILT_DEGREES[0] == 0 and TILT_DEGREES == sorted(TILT_DEGREES)


def test_tilted_reset_adds_the_angle_on_top_of_the_reset_noise(env):
    plain, _ = env.reset(seed=11 * 1000 + 500 + 3)
    tilted = tilted_reset(env, 11, 3, 6)
    assert tilted.dtype == np.float32
    np.testing.assert_array_equal(tilted[[0, 1, 3]], plain[[0, 1, 3]])
    assert tilted[2] == pytest.approx(plain[2] + np.radians(6), abs=1e-6)
    # The environment steps from its internal state, so that is what must be tilted.
    np.testing.assert_allclose(env.unwrapped.state, tilted, atol=1e-6)
    # Level 0 leaves the environment exactly as experiment 8's reset left it.
    untouched = tilted_reset(env, 11, 3, 0)
    np.testing.assert_array_equal(untouched, plain)


def test_seen_values_are_experiment_8_scores_plus_the_models_own_angle_error(ensemble):
    agent = make_lqr_agent(CartPoleDynamics())
    for state in [np.array([.05, -.1, .02, .1]), np.array([-.3, .4, .12, .2])]:
        for scale in (0, 1, 3, 10):
            seen, theta_error = seen_values(agent, ensemble, state, scale)
            np.testing.assert_array_equal(seen, planner_values(agent, ensemble, state, scale))
            expected = np.mean([abs(ensemble.predict(state, a)[0][2] - agent.dynamics.step(state, a)[0][2])
                                for a in (0, 1)])
            assert theta_error == pytest.approx(expected)   # unscaled, whatever the scale


def test_zero_tilt_reproduces_experiment_8(env, ensemble):
    agent = make_lqr_agent(CartPoleDynamics())
    for scale in (0, 1, 10, 100):
        new = rollout(env, agent, ensemble, seed=11, episode=0, scale=scale, degrees=0)
        old = lqr_rollout(env, agent, ensemble, seed=11, episode=0, scale=scale)
        assert set(SHARED_COLUMNS) == set(old)
        for key in SHARED_COLUMNS:
            assert _same(new[key], old[key]), key


def test_an_exact_model_never_fails_the_condition_at_any_tilt(env):
    dyn = CartPoleDynamics()
    agent, oracle = make_lqr_agent(dyn), _Stub(dyn, np.zeros(4))
    for degrees in TILT_DEGREES:
        truth = rollout(env, agent, oracle, 22, 3, 0, degrees)
        assert truth['steps'] == truth['return_value'] == 500   # the ladder is recoverable
        assert truth['theta_max'] >= np.radians(degrees) - .05
        for scale in (1, 10, 1000):
            r = rollout(env, agent, oracle, 22, 3, scale, degrees)
            assert r['flips'] == r['condition_fails'] == 0
            assert r['median_score_error'] == 0 and r['mean_theta_error'] == 0
            assert r['return_value'] == truth['return_value']


def test_a_constant_bias_gives_the_declared_score_error(env):
    dyn = CartPoleDynamics()
    agent, bias = make_lqr_agent(dyn), np.array([.001, -.002, .0005, .001])
    stub = _Stub(dyn, bias)
    state = np.array([.02, .1, -.01, .05])
    for scale in (1, 3, 10):
        seen, theta_error = seen_values(agent, stub, state, scale)
        truth = agent.get_action_values(state)
        assert theta_error == pytest.approx(abs(bias[2]))
        assert np.max(np.abs(seen - truth)) == pytest.approx(
            max(abs(planner_values(agent, stub, state, scale)[a] - truth[a]) for a in (0, 1)))


def test_every_differing_decision_sits_inside_a_condition_failure(env, ensemble):
    agent = make_lqr_agent(CartPoleDynamics())
    seen_a_flip = False
    for degrees in (0, 9):
        for scale in (1, 10, 100):
            r = rollout(env, agent, ensemble, 11, 0, scale, degrees)
            assert r['flips'] <= r['condition_fails']
            assert r['steps'] >= r['condition_fails'] + r['ties']
            seen_a_flip |= r['flips'] > 0
    assert seen_a_flip   # an untrained ensemble disagrees somewhere, so the bound was exercised


def _analyze():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_results.py'
    spec = importlib.util.spec_from_file_location('analyze_results', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_safety_scale_per_tilt_follows_the_declared_rule():
    analyze = _analyze()
    # Lower bound keeps 95% of the level's own truth up to 10 at 0 degrees and only up to 1 at 9.
    limit = {0: 10, 3: 10, 6: 3, 9: 1}
    rows = []
    for degrees in TILT_DEGREES:
        for i, seed in enumerate(SEEDS):
            for scale in SCALES:
                ret = 500. if scale <= limit[degrees] else 500. - 10 * scale - 20 * (i % 3)
                ret = max(ret, 1.)
                rows.append(dict(tilt_deg=str(degrees), seed=str(seed), episode='0', error_scale=str(scale),
                                 return_value=str(ret), steps=str(int(ret)), flips='0' if scale == 0 else '1',
                                 flip_margin_rank='nan' if scale == 0 else '5.0', condition_fails='0' if scale == 0 else '2',
                                 median_score_error='0' if scale == 0 else str(.01 * scale),
                                 mean_theta_error=str(np.radians(.5 + degrees / 9)), theta_max=str(np.radians(degrees + 1)),
                                 median_margin=str(.7 - .01 * degrees)))
    out = analyze.start_extras(rows)
    assert {d: out[str(d)]['k95'] for d in TILT_DEGREES} == limit
    nine = out['9']['levels']
    assert nine['1']['fail_rate']['mean'] == pytest.approx(2 / 500)
    assert nine['0']['theta_error']['mean'] == pytest.approx(1.5)     # degrees
    assert nine['10']['score_error']['mean'] == pytest.approx(.1)
    assert out['0']['levels']['0']['theta_peak']['mean'] == pytest.approx(1.)
    assert out['9']['levels']['1']['margin']['mean'] == pytest.approx(.61)


def test_experiment_8_summary_is_unchanged_by_the_shared_helper():
    analyze = _analyze()
    rows = []
    for controller in ('lqr', 'handset'):
        for i, seed in enumerate(SEEDS):
            for scale in SCALES:
                ret = 500. if scale <= 10 else 500. - scale - 20 * (i % 3)
                rows.append(dict(controller=controller, seed=str(seed), episode='0',
                                 error_scale=str(scale), return_value=str(ret), steps=str(int(ret)),
                                 flips='0' if scale == 0 else '1',
                                 flip_margin_rank='nan' if scale == 0 else '5.0'))
    out = analyze.lqr_extras(rows)
    assert out['k95'] == 10
    assert out['lqr']['30']['return_value']['mean'] == pytest.approx(500 - 30 - 20)
    assert out['handset']['1']['flip_rank']['mean'] == pytest.approx(5.)
