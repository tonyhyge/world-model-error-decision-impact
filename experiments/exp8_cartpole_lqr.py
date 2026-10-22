"""CartPole with a competent reference, and the learned model's error scaled up.

Experiment 2 asks whether the learned world model changes the return, but its
hand-set reference keeps the pole up for only about 150 of 500 steps, so the
return comparison could not be resolved. Here the same learned ensembles (same
data, same training, same seeds) are planned with two references: the hand-set
score of experiment 2 and the LQR cost-to-go built from the same state cost.

The model's own prediction error is then scaled by k: the planner sees
s' + k (s'_model - s'), where s' is the true next state. k = 0 is the true
dynamics and k = 1 the learned model itself; larger k keep the direction and
the state dependence of the error and only change its size. The grid of k, the
controllers, the episodes and the summary criteria are fixed in docs/PROTOCOL.md
before the run.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments.common import SEEDS, write_csv

SCALES = [0, 1, 3, 10, 30, 100, 300, 1000]
CONTROLLERS = ['lqr', 'handset']
EPISODES = 20
ROLLOUT_SEED_OFFSET = 500   # the paired-rollout resets of experiment 2
MAX_STEPS = 500
THETA_LIMIT = 12 * np.pi / 180


def train_ensemble(seed, agent):
    """Collection and fitting exactly as in experiments 2 and 6."""
    import torch
    import gymnasium as gym
    from src.models.ensemble_dynamics import MLPEnsembleDynamics
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make('CartPole-v1')
    data = []
    for ep in range(20):
        s, _ = env.reset(seed=seed * 1000 + ep)
        for _ in range(30):
            a = int(rng.integers(2)) if rng.random() < .2 else agent.select_action(s)
            ns, _, term, trunc, _ = env.step(a)
            data.append((s.copy(), a, ns.copy()))
            s = ns
            if term or trunc:
                break
    states = np.array([d[0] for d in data])
    actions = np.array([d[1] for d in data])
    next_states = np.array([d[2] for d in data])
    ensemble = MLPEnsembleDynamics(num_models=5, hidden_dim=64)
    for _ in range(120):
        order = rng.permutation(len(data))
        for start in range(0, len(data), 32):
            ix = order[start:start + 32]
            ensemble.train_step(states[ix], actions[ix], next_states[ix])
    return ensemble, env


def planner_values(agent, ensemble, state, scale):
    """Action scores the planner sees when the model error is scaled by `scale`."""
    if scale == 0:
        return agent.get_action_values(state)
    values = []
    for action in (0, 1):
        predicted = ensemble.predict(state, action)[0]
        if scale != 1:
            true_next = agent.dynamics.step(state, action)[0]
            predicted = true_next + scale * (predicted - true_next)
        done = abs(predicted[0]) > 2.4 or abs(predicted[2]) > THETA_LIMIT
        values.append(1. if done else 1. + agent.gamma * agent.evaluate_v(predicted))
    return np.array(values)


def rollout(env, agent, ensemble, seed, episode, scale):
    """One episode; a decision difference is counted against the true scores at the same state."""
    state, _ = env.reset(seed=seed * 1000 + ROLLOUT_SEED_OFFSET + episode)
    margins, flip_steps, ties = [], [], 0
    total = 0.
    for step in range(MAX_STEPS):
        truth = agent.get_action_values(state)
        seen = truth if scale == 0 else planner_values(agent, ensemble, state, scale)
        reference_action = int(truth[1] >= truth[0])
        action = int(seen[1] >= seen[0])
        margins.append(abs(truth[1] - truth[0]))
        if truth[0] == truth[1]:
            ties += 1   # both pushes end the episode: nothing to choose
        elif action != reference_action:
            flip_steps.append(step)
        state, reward, term, trunc, _ = env.step(action)
        total += reward
        if term or trunc:
            break
    margins = np.array(margins)
    # Where the differing decisions sit among the margins of the same episode:
    # near 0 means at the closest calls, near 50 means at typical states.
    ranks = [100. * np.mean(margins < margins[k]) for k in flip_steps]
    return dict(return_value=total, steps=len(margins), flips=len(flip_steps), ties=ties,
                first_flip_step=flip_steps[0] if flip_steps else -1,
                flip_margin_rank=float(np.mean(ranks)) if ranks else float('nan'),
                median_margin=float(np.median(margins)))


def run_seed(seed):
    import torch
    from src.envs.cartpole_continuous import CartPoleDynamics, CartPoleCompetentAgent
    from src.planning.lqr import make_lqr_agent
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dyn = CartPoleDynamics()
    handset = CartPoleCompetentAgent(dyn)
    ensemble, env = train_ensemble(seed, handset)
    agents = {'lqr': make_lqr_agent(dyn), 'handset': handset}
    rows = []
    for controller in CONTROLLERS:
        for episode in range(EPISODES):
            for scale in SCALES:
                result = rollout(env, agents[controller], ensemble, seed, episode, scale)
                rows.append(dict(controller=controller, seed=seed, episode=episode,
                                 error_scale=scale, **result))
    env.close()
    print(f'CartPole LQR seed {seed} complete', flush=True)
    return rows


def run(workers=None):
    seeds = list(SEEDS)
    workers = workers or min(8, len(seeds))
    # Seeds are independent and each worker reseeds torch and numpy itself, so
    # the rows do not depend on the number of processes. The executor raises if
    # a worker dies instead of waiting for it forever.
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        rows = [row for part in pool.map(run_seed, seeds) for row in part]
    write_csv('exp8_cartpole_lqr.csv', rows)


if __name__ == '__main__':
    run()
