"""Fixed real-interaction budget; exact greedy-policy evaluation in the true MDP."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments.common import SEEDS,write_csv
from src.envs.gridworld_mdp import make_choice_gridworld
from src.planning.dp import expected_discounted_return, value_iteration
from src.baselines.tabular_baselines import QLearningAgent,DynaQAgent,ReplayQLearningAgent

LEARNING_RATE=.15
EXTRA_UPDATES=5  # planning or replay updates after each real one
MATCHED_RATE=LEARNING_RATE/(1+EXTRA_UPDATES)  # same total step size per interaction as Q-learning
# (algorithm, planning noise, learning rate). The rows at MATCHED_RATE are the post-hoc check.
CONFIGS=[('Q-learning',0.,LEARNING_RATE),('Dyna-Q',0.,LEARNING_RATE),('Dyna-Q',.15,LEARNING_RATE),
         ('Dyna-Q',.35,LEARNING_RATE),('Q-replay',0.,LEARNING_RATE),
         ('Q-replay-matched',0.,MATCHED_RATE),('Dyna-Q-matched',0.,MATCHED_RATE),('Dyna-Q-matched',.35,MATCHED_RATE)]


def make_agent(name,noise,rate,gamma):
    shared=dict(lr=rate,gamma=gamma,epsilon=.15)
    if name=='Q-learning': return QLearningAgent(16,4,**shared)
    if name.startswith('Q-replay'): return ReplayQLearningAgent(16,4,replay_steps=EXTRA_UPDATES,**shared)
    return DynaQAgent(16,4,planning_steps=EXTRA_UPDATES,noise_level=noise,**shared)


def run_seed(seed):
    env=make_choice_gridworld(height=4,width=4)
    _,_,optimal=value_iteration(env)
    optimal_return=expected_discounted_return(env,optimal)
    records=[]
    for name,noise,rate in CONFIGS:
        rng=np.random.default_rng(seed)
        planning_rng=np.random.default_rng(seed+100000)
        agent=make_agent(name,noise,rate,env.gamma)
        state=0; episode_steps=0
        for step in range(5001):
            if step%100==0:
                pi=agent.Q.argmax(axis=1)
                j=expected_discounted_return(env,pi)
                records.append(dict(seed=seed,algorithm=name,noise_level=noise,learning_rate=rate,
                    real_steps=step,planning_updates=step*(0 if name=='Q-learning' else EXTRA_UPDATES),
                    greedy_return=j,optimal_return=optimal_return,policy_loss=optimal_return-j))
            if step==5000: break
            a=agent.select_action(state,rng)
            ns=int(rng.choice(16,p=env.transitions[state,a]))
            reward=float(env.rewards[state,a])
            done=ns==env.goal_state
            if name=='Q-learning': agent.update(state,a,reward,ns,done)
            else: agent.update(state,a,reward,ns,done,planning_rng)
            episode_steps+=1
            state=0 if done or episode_steps>=100 else ns
            if state==0: episode_steps=0
    return records


def run():
    with Pool(4) as pool:
        records=[r for rows in pool.imap(run_seed,SEEDS) for r in rows]
    print(f'Baselines: {len(SEEDS)} seeds x {len(CONFIGS)} configurations complete',flush=True)
    write_csv('exp3_baseline_results.csv',records)


if __name__=='__main__': run()
