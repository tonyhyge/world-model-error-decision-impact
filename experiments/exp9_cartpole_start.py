"""CartPole with the LQR reference from tilted starts: the safe error scale by situation.

Experiment 8 scales the learned model's own error from the standard reset,
where the pole is within 2.9 degrees of upright, and finds the return intact up
to ten times that error. Here the same learned ensembles, the same LQR
reference, the same error scales and the same reset draws are run from starts
where the pole is tilted a further 3, 6 or 9 degrees, so the controller has to
pass through states the training data covers thinly. The 0-degree level is
experiment 8 itself, value for value.

Two per-step quantities are added. The score error e_Q = max_a |q_seen - q_true|
is what the planner's mistake is worth in the reference's own units, and a step
fails the preservation condition of Chapter 2 when the true margin is at most
2 e_Q: every differing decision must sit inside such a step. The model's own
error in the predicted pole angle is recorded unscaled, so the levels can be
compared on how wrong the model is where the controller actually goes. The
tilt ladder, the added quantities and the summary criteria are fixed in
docs/PROTOCOL.md before the run.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments.common import SEEDS, write_csv
from experiments.exp8_cartpole_lqr import (EPISODES, MAX_STEPS, ROLLOUT_SEED_OFFSET, SCALES,
                                           THETA_LIMIT, train_ensemble)

TILT_DEGREES = [0, 3, 6, 9]
# The columns experiment 8 also records; at 0 degrees they must agree exactly.
SHARED_COLUMNS = ['return_value', 'steps', 'flips', 'ties', 'first_flip_step',
                  'flip_margin_rank', 'median_margin']
CONDITION_TOLERANCE = 1e-9


def tilted_reset(env, seed, episode, degrees):
    """Experiment 8's reset, with the pole tilted a further `degrees` on top of the reset noise."""
    observation, _ = env.reset(seed=seed * 1000 + ROLLOUT_SEED_OFFSET + episode)
    if degrees == 0:
        return observation   # untouched: this level reproduces experiment 8
    inner = env.unwrapped
    inner.state = inner.state + np.array([0., 0., np.radians(degrees), 0.])
    return np.array(inner.state, dtype=np.float32)


def seen_values(agent, ensemble, state, scale):
    """Experiment 8's planner scores at `scale`, and the model's own error in the pole angle."""
    theta_errors, values = [], []
    for action in (0, 1):
        true_next = agent.dynamics.step(state, action)[0]
        predicted = ensemble.predict(state, action)[0]
        theta_errors.append(abs(float(predicted[2]) - float(true_next[2])))
        if scale != 1:
            predicted = true_next + scale * (predicted - true_next)
        done = abs(predicted[0]) > 2.4 or abs(predicted[2]) > THETA_LIMIT
        values.append(1. if done else 1. + agent.gamma * agent.evaluate_v(predicted))
    seen = agent.get_action_values(state) if scale == 0 else np.array(values)
    return seen, float(np.mean(theta_errors))


def rollout(env, agent, ensemble, seed, episode, scale, degrees):
    """One episode from a tilted start; differing decisions and condition failures per step."""
    state = tilted_reset(env, seed, episode, degrees)
    margins, score_errors, theta_errors, flip_steps = [], [], [], []
    ties = fails = 0
    total, theta_max = 0., abs(float(state[2]))
    for step in range(MAX_STEPS):
        truth = agent.get_action_values(state)
        seen, theta_error = seen_values(agent, ensemble, state, scale)
        reference_action = int(truth[1] >= truth[0])
        action = int(seen[1] >= seen[0])
        margin = abs(truth[1] - truth[0])
        score_error = float(np.max(np.abs(seen - truth)))
        margins.append(margin)
        score_errors.append(score_error)
        theta_errors.append(theta_error)
        if truth[0] == truth[1]:
            ties += 1   # both pushes end the episode: nothing to choose
        else:
            fails += margin <= 2 * score_error + CONDITION_TOLERANCE
            if action != reference_action:
                flip_steps.append(step)
        state, reward, term, trunc, _ = env.step(action)
        total += reward
        theta_max = max(theta_max, abs(float(state[2])))
        if term or trunc:
            break
    margins = np.array(margins)
    ranks = [100. * np.mean(margins < margins[k]) for k in flip_steps]
    return dict(return_value=total, steps=len(margins), flips=len(flip_steps), ties=ties,
                first_flip_step=flip_steps[0] if flip_steps else -1,
                flip_margin_rank=float(np.mean(ranks)) if ranks else float('nan'),
                median_margin=float(np.median(margins)),
                condition_fails=int(fails), median_score_error=float(np.median(score_errors)),
                mean_theta_error=float(np.mean(theta_errors)), theta_max=float(theta_max))


def run_seed(seed):
    import torch
    from src.envs.cartpole_continuous import CartPoleDynamics, CartPoleCompetentAgent
    from src.planning.lqr import make_lqr_agent
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dyn = CartPoleDynamics()
    ensemble, env = train_ensemble(seed, CartPoleCompetentAgent(dyn))   # experiment 8's model
    agent = make_lqr_agent(dyn)
    rows = []
    for degrees in TILT_DEGREES:
        for episode in range(EPISODES):
            for scale in SCALES:
                result = rollout(env, agent, ensemble, seed, episode, scale, degrees)
                rows.append(dict(tilt_deg=degrees, seed=seed, episode=episode,
                                 error_scale=scale, **result))
    env.close()
    print(f'CartPole tilted-start seed {seed} complete', flush=True)
    return rows


def run(workers=None):
    seeds = list(SEEDS)
    workers = workers or min(8, len(seeds))
    # Seeds are independent and each worker reseeds torch and numpy itself, so
    # the rows do not depend on the number of processes.
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        rows = [row for part in pool.map(run_seed, seeds) for row in part]
    write_csv('exp9_cartpole_start.csv', rows)


if __name__ == '__main__':
    run()
