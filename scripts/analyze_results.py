"""Regenerate summary.json, TeX tables and vector figures from committed CSVs.

Every number the report quotes is computed here, from the result CSVs and the
frozen MuJoCo evidence, and written out as a LaTeX macro or table. Nothing is
typed into the prose by hand, so the text cannot drift from the run.
"""
import re,sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import nct, percentileofscore, rankdata, spearmanr, ttest_1samp, wilcoxon
from scipy.stats import t as student_t
import plot_results
from experiments.common import (ROOT, MAGNITUDES, SEEDS, read_csv, mean_ci, auc,
                                cluster_bootstrap_ci)
from experiments.exp4_fork_signed_direction import PAIR_MAGNITUDES
from experiments.exp5_mujoco_signal_audit import HOSTS, HOST_SEEDS, CHECKPOINTS, cell_name, load_cell
from experiments.exp8_cartpole_lqr import (SCALES as LQR_SCALES, MAX_STEPS as LQR_MAX_STEPS,
                                           EPISODES as LQR_EPISODES)
from experiments.exp9_cartpole_start import TILT_DEGREES
from src.envs.gridworld_mdp import make_choice_gridworld
from src.envs.cartpole_continuous import CartPoleDynamics, CartPoleCompetentAgent
from src.planning.dp import value_iteration, expected_discounted_return, to_policy_matrix
from src.corruptions.injector import inject_perturbation
from src.corruptions.matched_pairs import generate_matched_error_pair
from src.metrics.diagnostics import compute_action_margin, compute_runner_up_action

SUMMARY={}
BASELINE_LABELS=[('Q-learning',0.,'Q-learning'),('Dyna-Q',0.,'Dyna-Q: không thêm nhiễu'),
    ('Dyna-Q',.15,'Dyna-Q: nhiễu 15%'),('Dyna-Q',.35,'Dyna-Q: nhiễu 35%'),
    ('Q-replay',0.,'Q-learning + replay')]
# Post-hoc check: learning rate divided by the six updates per interaction.
MATCHED_LABELS=[('Q-replay-matched',0.,'Q-learning + replay'),('Dyna-Q-matched',0.,'Dyna-Q: không thêm nhiễu'),
    ('Dyna-Q-matched',.35,'Dyna-Q: nhiễu 35%')]
# exp3 runs five planning updates per real one, so a corrupted planning share p
# is a share 5p/6 of every update the agent makes.
PLANNING_STEPS=5
SIGNALS=['sigma_dyn','sigma_Q','sigma_grad_aQ','S_cont','disag_A']
SIGNAL_TEX={'sigma_dyn':r'$\sigma_{\mathrm{dyn}}$','sigma_Q':r'$\sigma_Q$',
            'sigma_grad_aQ':r'$\sigma_{\nabla_a Q}$','S_cont':r'$S_{\mathrm{cont}}$',
            'disag_A':r'$\mathrm{disag}_A$'}
FROZEN=ROOT/'results'/'mujoco_signal_audit'

def values(rows,key):return np.array([float(r[key]) for r in rows])
def subset(rows,**kw):return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def seed_mean(rows,key):return [float(values(subset(rows,seed=s),key).mean()) for s in SEEDS]
def columns(rows,*keys):return [values(rows,k) for k in keys]
def by_seed(seed,x,mask=True):return np.array([x[mask&(seed==s)].mean() for s in SEEDS])
def p_value(x):return float(ttest_1samp(np.asarray(x,float),0.).pvalue)


def power(n,delta,sd):
    """Two-sided one-sample t-test power, from the noncentral t distribution."""
    df=n-1;shift=delta/(sd/np.sqrt(n));crit=student_t.ppf(.975,df)
    return float(1-nct.cdf(crit,df,shift)+nct.cdf(-crit,df,shift))


def smallest(candidates,ok):return next(c for c in candidates if ok(c))


def holm(pvalues):
    """Holm step-down adjustment of a {name: p} family."""
    order=sorted(pvalues,key=pvalues.get);adjusted={};running=0.
    for i,name in enumerate(order):
        running=max(running,min(1.,(len(order)-i)*pvalues[name]));adjusted[name]=running
    return adjusted


class Context:
    """Everything the figure module needs, so plotting never re-reads a CSV."""
    col=staticmethod(values)
    sub=staticmethod(subset)
    baseline_labels=BASELINE_LABELS

    def __init__(self,**kw):self.__dict__.update(kw)


def grid_extras(grid,env,pi,margin):
    """Random branch per level, and the inference the 24 states actually support."""
    seed,state,level,flip,loss=columns(grid,'seed','state','requested_l1','decision_flip','policy_loss')
    narrow=np.array([r['group']=='narrow' for r in grid]);out={'by_level':{}}
    for m in MAGNITUDES:
        at=level==m;low,high=by_seed(seed,flip,at&narrow)*100,by_seed(seed,flip,at&~narrow)*100
        out['by_level'][str(m)]=dict(flip_narrow=mean_ci(low),flip_wide=mean_ci(high),
            flip_difference=mean_ci(low-high),loss_narrow=mean_ci(by_seed(seed,loss,at&narrow)),
            loss_wide=mean_ci(by_seed(seed,loss,at&~narrow)))
    out['flip_wide_max']=max(d['flip_wide']['mean'] for d in out['by_level'].values())
    out['seed_flip_difference']=mean_ci(by_seed(seed,flip,narrow)-by_seed(seed,flip,~narrow))
    # The margin groups are fixed properties of 24 states; seeds only redraw
    # the perturbation. Resampling states shows how little 24 states pin down.
    rate=np.array([flip[state==s].mean() for s in range(24)]);m=margin[:-1]
    low,high=rate[m<np.median(m)],rate[m>=np.median(m)];observed=float(low.mean()-high.mean())
    rng=np.random.default_rng(0)
    draws=[rng.choice(low,len(low)).mean()-rng.choice(high,len(high)).mean() for _ in range(20000)]
    out['state_bootstrap']=dict(mean=observed,low=float(np.percentile(draws,2.5)),
                                high=float(np.percentile(draws,97.5)),n=24)
    rng=np.random.default_rng(0);hits=0
    for _ in range(10000):
        order=rng.permutation(24);hits+=int(rate[order[:len(low)]].mean()-rate[order[len(low):]].mean()>=observed-1e-15)
    out['state_permutation_p']=(hits+1)/10001  # one-sided: low margin flips more
    out['state_spearman']=float(spearmanr(m,rate).statistic)
    out['flip_states']=int((rate>0).sum())
    out['optimal_return']=expected_discounted_return(env,pi)
    lossy=loss>1e-9
    out['loss_share_no_flip']=100*float((flip[lossy]==0).mean())
    near_goal=np.isin(state,[env.pos_to_state(3,4),env.pos_to_state(4,3)])
    out['loss_share_near_goal']=100*float(loss[near_goal].sum()/loss.sum())
    # Loss of the single switch to the runner-up at the start cell (0,0), the lowest-margin state;
    # rows whose loss equals it lost return only through that switch, whatever state was perturbed.
    alt=np.array(pi).copy();alt[0]=compute_runner_up_action(value_iteration(env)[1])[0]
    origin=out['optimal_return']-expected_discounted_return(env,alt);out['origin_flip_loss']=float(origin)
    at=level==MAGNITUDES[0];same=np.isclose(loss,origin,rtol=0,atol=1e-9)
    out['origin_share_low_level']={g:100*float(loss[at&sel&same].sum()/loss[at&sel].sum())
                                   for g,sel in (('narrow',narrow),('wide',~narrow))}
    # Ordering of the group means once the two near-goal cells (reward caveat) are left out.
    keep=~near_goal
    out['no_goal_wide_larger']=int(sum(loss[(level==m)&keep&~narrow].mean()>loss[(level==m)&keep&narrow].mean()
                                       for m in MAGNITUDES))
    # State-level bootstrap CIs for H1 policy loss difference (narrow - wide) per level.
    rng_h1=np.random.default_rng(0)
    out['loss_state_bootstrap']={}
    for mv in MAGNITUDES:
        sl=np.array([loss[(level==mv)&(state==st)].mean() for st in range(24)])
        lo,hi=sl[m<np.median(m)],sl[m>=np.median(m)];obs_l=float(lo.mean()-hi.mean())
        dr=[rng_h1.choice(lo,len(lo)).mean()-rng_h1.choice(hi,len(hi)).mean() for _ in range(20000)]
        out['loss_state_bootstrap'][str(mv)]=dict(mean=obs_l,low=float(np.percentile(dr,2.5)),high=float(np.percentile(dr,97.5)),n=24)
    return out


def exact_pairs(env,v,pi):
    """Enumerate every feasible reflection the sampler can draw, with its weight.

    The sampler picks a successor couple uniformly at each state and level, so
    each intervention carries weight 1/len(couples) within its state and level.
    """
    rows=[]
    for s in range(24):
        a=int(pi[s]);p=env.transitions[s,a];support=np.flatnonzero(p>1e-12)
        couples=[(int(i),int(j)) for i in support for j in support if v[j]-v[i]>1e-10]
        for m in MAGNITUDES:
            for low,high in couples:
                mass=min(m/2,p[low],p[high]);delta=np.zeros(env.num_states);delta[low],delta[high]=mass,-mass
                down,up=inject_perturbation(env,s,a,delta),inject_perturbation(env,s,a,-delta)
                rows.append((m,1/len(couples),int(down.pi_model[s]!=a),down.compute_policy_loss(),
                             up.compute_policy_loss(),int(down.pi_model[0]!=pi[0]),int(up.pi_model[0]!=pi[0])))
    return np.array(rows,float).T


def pair_extras(pairs,env,v,pi,optimal):
    """Reflection pairs reported by level, plus the exact population value."""
    seed,state,level,l1,proj,ld,lu,fd=columns(pairs,'seed','state','requested_l1','l1_down',
                                             'projection_down','loss_down','loss_up','flip_down')
    diff=ld-lu;out={'by_level':{}}
    for m in MAGNITUDES:
        at=level==m;per=by_seed(seed,diff,at)
        out['by_level'][str(m)]=dict(l1=float(l1[at].mean()),flip_down=mean_ci(by_seed(seed,fd,at)*100),
            loss_down=mean_ci(by_seed(seed,ld,at)),loss_up=mean_ci(by_seed(seed,lu,at)),
            difference=mean_ci(per),p=p_value(per),positive_seeds=int((per>0).sum()))
    # Only two realized errors exist, so weight them equally instead of 1:3.
    out['equal_weight_difference']=mean_ci(.5*by_seed(seed,diff,level==.05)+.5*by_seed(seed,diff,level==.15))
    near_goal=np.isin(state,[env.pos_to_state(3,4),env.pos_to_state(4,3)])
    out['near_goal_excluded']={str(m):mean_ci(by_seed(seed,diff,(level==m)&~near_goal)) for m in (.05,.15)}
    out['observed_interventions']=len({(int(s),round(p,12),round(x,6)) for s,p,x in zip(state,proj,l1)})
    m,w,flip,loss_down,loss_up,origin_down,origin_up=exact_pairs(env,v,pi)
    def design(x,mask=None):
        mask=np.ones(len(x),bool) if mask is None else mask
        return float((x*w)[mask].sum()/w[mask].sum())
    out['distinct_interventions']=2*int((m==MAGNITUDES[0]).sum())
    out['exact']=dict(difference=design(loss_down-loss_up),flip_down=100*design(flip),
        by_level={str(k):design(loss_down-loss_up,m==k) for k in MAGNITUDES},
        origin_share_down=100*float((loss_down*w*origin_down).sum()/(loss_down*w).sum()),
        origin_share_up=100*float((loss_up*w*origin_up).sum()/(loss_up*w).sum()))
    # State-level bootstrap CIs over the 24 non-goal states for H2 exact population loss difference.
    rng_h2=np.random.default_rng(0)
    out['exact_state_bootstrap']={}
    for lv_m in (.05,.15):
        by_st=[]
        for st_i in range(24):
            aa=int(pi[st_i]);pp=env.transitions[st_i,aa];sup=np.flatnonzero(pp>1e-12)
            cps=[(int(ii),int(jj)) for ii in sup for jj in sup if v[jj]-v[ii]>1e-10]
            ds=[]
            for lo_i,hi_i in cps:
                ms=min(lv_m/2,pp[lo_i],pp[hi_i]);dd=np.zeros(env.num_states);dd[lo_i],dd[hi_i]=ms,-ms
                ds.append(inject_perturbation(env,st_i,aa,dd).compute_policy_loss()-inject_perturbation(env,st_i,aa,-dd).compute_policy_loss())
            by_st.append(np.mean(ds))
        by_st=np.array(by_st)
        dr=[rng_h2.choice(by_st,len(by_st)).mean() for _ in range(20000)]
        out['exact_state_bootstrap'][str(lv_m)]=dict(mean=float(by_st.mean()),low=float(np.percentile(dr,2.5)),high=float(np.percentile(dr,97.5)),n=24)
    out['exact']['relative_to_optimal']=abs(out['exact']['difference'])/optimal
    out['loss_down_relative_percent']=100*SUMMARY['pair_loss_down']['mean']/optimal
    # The extreme couple of experiment 4, transplanted onto this GridWorld.
    out['extreme']={}
    for k in (.05,.15):
        couples=[generate_matched_error_pair(env,s,int(pi[s]),k,None) for s in range(24)]
        out['extreme'][str(k)]=float(np.mean([a.compute_policy_loss()-b.compute_policy_loss() for a,b in couples]))
    return out


def null_model_auc(seed,mse,points=2000,rng_seed=12345):
    """AUROC of -m when the model is the true dynamics plus matched i.i.d. noise.

    If the margin ranks flips this well with no learned structure at all, a
    high AUROC is a property of the margin, not evidence about the model.
    """
    dyn=CartPoleDynamics();agent=CartPoleCompetentAgent(dyn);rng=np.random.default_rng(rng_seed)
    limit=12*np.pi/180;per=[]
    for s in SEEDS:
        sigma=np.sqrt(mse[seed==s].mean());margins,flips=[],[]
        for _ in range(points):
            state=rng.uniform([-.8,-.8,-.12,-.8],[.8,.8,.12,.8]);q=agent.get_action_values(state);noisy=[]
            for a in (0,1):
                ns=dyn.step(state,a)[0]+rng.normal(0,sigma,4)
                noisy.append(1. if abs(ns[0])>2.4 or abs(ns[2])>limit else 1.+agent.gamma*agent.evaluate_v(ns))
            margins.append(abs(q[1]-q[0]));flips.append(int(int(q[1]>=q[0])!=int(noisy[1]>=noisy[0])))
        per.append(auc(np.array(flips),-np.array(margins)))
    return per


def rollout_power(roll):
    """Variance split and power of the paired CartPole return difference."""
    table={(int(r['seed']),int(r['episode']),r['policy']):float(r['return_value']) for r in roll}
    episodes=sorted({k[1] for k in table})
    paired=np.array([[table[(s,e,'learned_model')]-table[(s,e,'reference')] for e in episodes] for s in SEEDS])
    means=paired.mean(1);sd=float(means.std(ddof=1));E=len(episodes);effect=abs(float(means.mean()))
    within=float(paired.var(axis=1,ddof=1).mean());between=max((E*means.var(ddof=1)-within)/E,0.)
    reference=np.array([v for k,v in table.items() if k[2]=='reference'])
    need=lambda n_ep:smallest(range(5,5000),lambda n:power(n,effect,np.sqrt(between+within/n_ep))>=.8)
    return dict(power=power(len(SEEDS),effect,sd),
                mde=smallest((k/100 for k in range(1,5000)),lambda d:power(len(SEEDS),d,sd)>=.8),
                seeds_needed_20=need(20),seeds_needed_100=need(100),var_within=within,var_between=float(between),
                icc=float(between/(between+within)),reference_max=float(reference.max()),
                reference_min=float(reference.min()))


def cart_extras(cart,hold,roll):
    """CartPole: null model, the eligible set, and the box versus the visited states."""
    seed,m,y,mse,qe=columns(cart,'seed','margin','decision_flip','pred_mse','q_error')
    eligible=m<=2*qe;out={'null_auc':mean_ci(null_model_auc(seed,mse))}
    out['eligible_auc']=mean_ci([auc(y[(seed==s)&eligible],-m[(seed==s)&eligible]) for s in SEEDS])
    out['eligible_share']=100*float(eligible.mean())
    out['q_error_auc']=mean_ci([auc(y[seed==s],qe[seed==s]) for s in SEEDS])
    out['flip_max_margin']=float(m[y==1].max());out['margin_p30']=float(np.quantile(m,.3))
    out['flip_max_percentile']=float(max(percentileofscore(m[seed==s],m[(seed==s)&(y==1)].max())
                                         for s in SEEDS if y[seed==s].any()))
    box=by_seed(seed,y)*100;out['box_prevalence']=mean_ci(box)
    hs,hm,hy,mm,sd,un=columns(hold,'seed','true_margin','decision_flip','model_margin','sigma_dyn','unprivileged_score')
    hep,hst=columns(hold,'episode','step')
    ep_lens=[int(hst[(hs==s)&(hep==e)].max())+1 for s in SEEDS for e in range(20)]
    out['holdout_ep_len_mean']=float(np.mean(ep_lens))
    out['holdout_ep_len_full']=int(sum(l==500 for l in ep_lens))
    keep=(hm>0)&(mm>0)
    out['holdout_dropped']=int((~keep).sum())
    out['holdout_dropped_pct']=100*float((~keep).mean())
    out['holdout_dropped_true']=int((hm==0).sum())
    out['holdout_dropped_model']=int((mm==0).sum())
    out['holdout_dropped_flips']=int(hy[~keep].sum())
    out['holdout_kept_n']=int(keep.sum())
    out['holdout_kept_flips']=int(hy[keep].sum())
    out['holdout_kept_prev_pooled']=100*float(hy[keep].mean())
    out['holdout_kept_prev']=mean_ci(by_seed(hs,hy,keep)*100)
    out['holdout_kept_minus_box']=mean_ci(by_seed(hs,hy,keep)*100-box)
    out['holdout_kept_auroc']={name:mean_ci([auc(hy[(hs==s)&keep],sign*arr[(hs==s)&keep]) for s in SEEDS])
                               for name,arr,sign in [('true_margin',hm,-1),('model_margin',mm,-1),('sigma_dyn',sd,1),('unprivileged_score',un,1)]}
    out['holdout_kept_gap']=mean_ci([auc(hy[(hs==s)&keep],-hm[(hs==s)&keep])-auc(hy[(hs==s)&keep],un[(hs==s)&keep]) for s in SEEDS])
    out['holdout_kept_sigma_minus_sm']=mean_ci([auc(hy[(hs==s)&keep],sd[(hs==s)&keep])-auc(hy[(hs==s)&keep],un[(hs==s)&keep]) for s in SEEDS])
    out['holdout_kept_sigma_minus_mhat']=mean_ci([auc(hy[(hs==s)&keep],sd[(hs==s)&keep])-auc(hy[(hs==s)&keep],-mm[(hs==s)&keep]) for s in SEEDS])
    keep_t=hm>0
    out['holdout_kept_true_only_sm']=mean_ci([auc(hy[(hs==s)&keep_t],un[(hs==s)&keep_t]) for s in SEEDS])
    out['holdout_kept_true_only_sigma']=mean_ci([auc(hy[(hs==s)&keep_t],sd[(hs==s)&keep_t]) for s in SEEDS])
    out['holdout_kept_true_only_sigma_minus_sm']=mean_ci([auc(hy[(hs==s)&keep_t],sd[(hs==s)&keep_t])-auc(hy[(hs==s)&keep_t],un[(hs==s)&keep_t]) for s in SEEDS])
    out['holdout_minus_box']=mean_ci(by_seed(hs,hy)*100-box)
    out['holdout_model_auc']=mean_ci([auc(hy[hs==s],-mm[hs==s]) for s in SEEDS])
    out['holdout_median_margin']=float(np.median(hm));out['box_median_margin']=float(np.median(m))
    below=hm<out['margin_p30']
    out['holdout_below_p30']=100*float(below.mean());out['holdout_near_rate']=100*float(hy[below].mean())
    out['holdout_sigma_minus_combined']=mean_ci([auc(hy[hs==s],sd[hs==s])-auc(hy[hs==s],un[hs==s]) for s in SEEDS])
    out['rollout']=rollout_power(roll)
    return out


def mixture_forecast(rhos=(.29,.35)):
    """Optimal policy of (1-rho)P + rho U on the 4x4 grid, goal mass kept."""
    env=make_choice_gridworld(4,4);_,_,pi=value_iteration(env);goal=env.goal_state;out={}
    for rho in rhos:
        P=env.transitions.copy();uniform=np.ones(env.num_states)/env.num_states
        for s in range(env.num_states):
            if s==goal:continue
            for a in range(env.num_actions):
                kept=P[s,a,goal];rest=P[s,a].copy();rest[goal]=0
                P[s,a]=(1-rho)*rest+rho*(1-kept)*uniform;P[s,a,goal]+=kept
        _,_,mixed=value_iteration(env.with_transitions(P))
        out[str(rho)]=dict(J=expected_discounted_return(env,mixed),policy_difference=int((mixed!=pi)[:-1].sum()))
    return out


def dyna_extras(base):
    """Q-learning versus Dyna-Q at the last checkpoint, late, and over the whole curve."""
    steps=sorted({int(r['real_steps']) for r in base})
    def curve(name,noise):
        lookup={(int(r['seed']),int(r['real_steps'])):float(r['greedy_return'])
                for r in subset(base,algorithm=name,noise_level=noise)}
        return np.array([[lookup[(s,k)] for k in steps] for s in SEEDS])
    Q,D0,D15,D35=curve('Q-learning',0.),curve('Dyna-Q',0.),curve('Dyna-Q',.15),curve('Dyna-Q',.35)
    out={'contrasts':{}};final_p={}
    for name,(a,b) in {'d0_q':(D0,Q),'d15_q':(D15,Q),'d35_q':(D35,Q),'d15_d0':(D15,D0),'d35_d0':(D35,D0)}.items():
        d=a-b;final_p[name]=p_value(d[:,-1])
        out['contrasts'][name]=dict(final=mean_ci(d[:,-1]),last10=mean_ci(d[:,-10:].mean(1)),
                                    curve=mean_ci(d.mean(1)),final_p=final_p[name],curve_p=p_value(d.mean(1)))
    # Three comparisons with Q-learning plus the two post-hoc ones with Dyna-Q 0%.
    out['final_p_holm']=holm(final_p)
    # Dose check outside the Holm family: does more planning noise lower the return further?
    d=D35-D15
    out['contrasts']['d35_d15']=dict(final=mean_ci(d[:,-1]),last10=mean_ci(d[:,-10:].mean(1)),
                                      curve=mean_ci(d.mean(1)),final_p=p_value(d[:,-1]))
    # Added after the mid-term committee asked for another benchmark; intervals only, outside the Holm family.
    RP=curve('Q-replay',0.)
    for name,d in {'replay_q':RP-Q,'d0_replay':D0-RP}.items():
        out['contrasts'][name]=dict(final=mean_ci(d[:,-1]),last10=mean_ci(d[:,-10:].mean(1)),
                                    curve=mean_ci(d.mean(1)),final_p=p_value(d[:,-1]))
    out['levels']={f'{name}_{noise}':dict(final=mean_ci(c[:,-1]),curve=mean_ci(c.mean(1)),
                                          final_vs_q=mean_ci(c[:,-1]-Q[:,-1]),curve_vs_q=mean_ci(c.mean(1)-Q.mean(1)))
                   for name,noise,_ in BASELINE_LABELS+MATCHED_LABELS for c in [curve(name,noise)]}
    out['d0_q_at']={str(k):mean_ci(D0[:,steps.index(k)]-Q[:,steps.index(k)]) for k in (300,500,1000,2000,3000)}
    d15=D15[:,-1]-Q[:,-1];sd=float(d15.std(ddof=1));effect=abs(float(d15.mean()))
    out['d15_q_wilcoxon_p']=float(wilcoxon(d15).pvalue);out['d15_q_power']=power(len(SEEDS),effect,sd)
    out['d15_q_seeds_needed']=smallest(range(5,5000),lambda n:power(n,effect,sd)>=.8)
    out['optimal_return']=float(base[0]['optimal_return'])
    out['noisy_update_share']={str(n):PLANNING_STEPS*n/(PLANNING_STEPS+1) for n in (.15,.35)}
    out['mixture']=mixture_forecast()
    return out


def fork_extras(fork,fork_ids):
    greedy=values(fork,'is_greedy_action')==1;diff=values(fork,'repair_difference');mdp=values(fork,'mdp_id')
    per_greedy=[diff[greedy&(mdp==i)].mean() for i in fork_ids]
    return dict(greedy_mdps_nonzero=int(sum(abs(x)>1e-12 for x in per_greedy)),
                opening_flips=int(values(fork,'flip_opening').sum()),rival_rows=int((~greedy).sum()),
                greedy_nonzero_pairs=int((greedy&(abs(diff)>1e-12)).sum()),
                greedy_negative_pairs=int((greedy&(diff<-1e-12)).sum()))


def law_extras(law,env,v,q,pi,margin):
    """kappa per state, the threshold over every rival, and the exact closed form."""
    g=env.gamma;runner=compute_runner_up_action(q)
    P=np.einsum('sa,sat->st',to_policy_matrix(pi,env.num_states,env.num_actions),env.transitions)
    M=np.linalg.inv(np.eye(env.num_states)-g*P)
    flip=values(law,'decision_flip');state=values(law,'state').astype(int);flipping={int(s) for s in state[flip==1]}
    rec=[]
    for s in range(env.num_states-1):
        a=int(pi[s]);p=env.transitions[s,a];support=np.flatnonzero(p>1e-12)
        ordered=support[np.argsort(v[support])];span=v[ordered[-1]]-v[ordered[0]];own=g*p@M[:,s]
        factor={b:1+own-g*env.transitions[s,b]@M[:,s] for b in range(env.num_actions) if b!=a}
        threshold={b:(q[s,a]-q[s,b])/(g*span*factor[b]) for b in factor};a2=int(runner[s])
        rec.append(dict(own=float(own),rival=float(1+own-factor[a2]),kappa=float(factor[a2]),
                        t_rival=float(threshold[a2]),t_min=float(min(threshold.values())),
                        binding=min(threshold,key=threshold.get)!=a2,
                        ratio=float(min(factor.values())/((1-g)*M[s,s]))))
    kappa=np.array([r['kappa'] for r in rec]);at=lambda r,c:rec[env.pos_to_state(r,c)]
    pred=values(law,'predicted_flip');capable=np.isin(state,sorted(flipping))
    out=dict(kappa_gc_star=at(0,1)['own'],kappa_gc_rival=at(0,1)['rival'],kappa_value=at(0,1)['kappa'],
        kappa_below_015=int((kappa<.15).sum()),kappa_below_03=int((kappa<.3).sum()),
        kappa_median=float(np.median(kappa)),gc_rival_max=max(r['rival'] for r in rec),
        binding_rival_states=int(sum(r['binding'] for r in rec)),tcrit_43_runner_up=at(4,3)['t_rival'],
        tcrit_43_min=at(4,3)['t_min'],min_tcrit_no_flip=min(r['t_min'] for s,r in enumerate(rec) if s not in flipping),
        kappa_ratio_min=min(r['ratio'] for r in rec),trivial_accuracy=100*float(1-flip.mean()),
        tp=int(((pred==1)&(flip==1)).sum()),tn=int(((pred==0)&(flip==0)).sum()),
        fp=int(((pred==1)&(flip==0)).sum()),fn=int(((pred==0)&(flip==1)).sum()),
        flippable_agreement=100*float((pred[capable]==flip[capable]).mean()),
        above_rows=int((values(law,'fraction_of_critical')>1.1).sum()),
        residual_factor=SUMMARY['law_margin_residual_naive']/SUMMARY['law_margin_residual'],
        sim_lemma_bound=g*.05*float(v.max()-v.min())/(2*(1-g)),margin_max=float(margin[:-1].max()))
    # Sherman-Morrison is exact while pi* stays optimal in the model.
    errors=[]
    for r in law:
        s=int(r['state']);a=int(pi[s]);p=env.transitions[s,a];support=np.flatnonzero(p>1e-12)
        ordered=support[np.argsort(v[support])];d=np.zeros(env.num_states)
        d[ordered[0]],d[ordered[-1]]=float(r['mass']),-float(r['mass'])
        if np.any(inject_perturbation(env,s,a,d).pi_model[:-1]!=pi[:-1]):continue
        exact=g*M[s,s]*(d@v)/(1-g*(d@M[:,s]));measured=float(r['measured_shift'])
        errors.append(abs(exact-measured)/abs(measured))
    out['sherman_morrison_rows']=len(errors);out['sherman_morrison_max_error']=float(max(errors))
    return out


def spearman_fast(x,ranked_y):
    rx=rankdata(x);rx=rx-rx.mean();ry=ranked_y-ranked_y.mean()
    return float(rx@ry/np.sqrt((rx@rx)*(ry@ry)))


def bonferroni_counts(replicates=4000,rng_seed=123):
    """Cells whose Bonferroni-12 trajectory-bootstrap interval stays below zero."""
    alpha=.05/(len(HOSTS)*len(HOST_SEEDS)*len(CHECKPOINTS));counts={'delta1':0,'delta2':0}
    for host in HOSTS:
        for seed in HOST_SEEDS:
            for step in CHECKPOINTS:
                cell=load_cell(host,seed,step);traj=cell['traj_id'];ids=np.unique(traj)
                index={i:np.flatnonzero(traj==i) for i in ids};rng=np.random.default_rng(rng_seed)
                draws={'delta1':[],'delta2':[]}
                for _ in range(replicates):
                    rows=np.concatenate([index[i] for i in rng.choice(ids,len(ids))])
                    y=rankdata(cell['lab_y_A'][rows]);base=spearman_fast(cell['sig_S_cont'][rows],y)
                    draws['delta2'].append(base-spearman_fast(cell['sig_sigma_dyn'][rows],y))
                    draws['delta1'].append(base-spearman_fast(cell['sig_sigma_Q'][rows],y))
                for k in counts:counts[k]+=int(np.quantile(draws[k],1-alpha/2)<0)
    return counts


def mujoco_extras(mj):
    """Per-cell table, signal means, Bonferroni and return trend."""
    order={h:i for i,h in enumerate(HOSTS)}
    rows=sorted(mj,key=lambda r:(order[r['env_id']],int(r['seed']),int(r['step'])));cells=[]
    for r in rows:
        name=cell_name(r['env_id'],int(r['seed']),int(r['step']))
        d3=json.loads((FROZEN/f'{name}_stats.json').read_text())['bootstrap']['delta3_Scont_minus_invCurv']
        cells.append(dict(env_id=r['env_id'],seed=int(r['seed']),step=int(r['step']),eval_return=float(r['eval_return']),
            delta1={k:float(r[f'delta1_{k}']) for k in ('mean','low','high')},
            delta2={k:float(r[f'delta2_{k}']) for k in ('mean','low','high')},
            delta3=dict(mean=d3['mean'],low=d3['ci_lo'],high=d3['ci_hi']),rho_random=float(r['rho_random_y_A']),
            best=max(SIGNALS,key=lambda s:float(r[f'rho_{s}_y_A']))))
    trend=spearmanr([c['eval_return'] for c in cells],[c['delta2']['mean'] for c in cells])
    best=max(cells,key=lambda c:c['eval_return'])
    return dict(cells=cells,delta3_source='frozen bootstrap (stats JSON)',
        delta1_negative=sum(c['delta1']['mean']<0 for c in cells),delta1_resolved=sum(c['delta1']['high']<0 for c in cells),
        delta1_above_zero=sum(c['delta1']['low']>0 for c in cells),delta3_resolved=sum(c['delta3']['low']>0 for c in cells),
        disag_wins=sum(c['best']=='disag_A' for c in cells),
        rho_y_A={s:float(np.mean([float(r[f'rho_{s}_y_A']) for r in mj])) for s in SIGNALS+['inv_curv','random']},
        return_spearman=float(trend.statistic),return_spearman_p=float(trend.pvalue),
        best_return=best['eval_return'],best_cell=f"{best['env_id']}, seed {best['seed']}, {best['step']//1000}k",
        best_delta2=best['delta2']['mean'],
        scont_worse_than_grad=sum(float(r['rho_S_cont_y_A'])<float(r['rho_sigma_grad_aQ_y_A']) for r in mj),
        bonferroni=bonferroni_counts())


def scale_levels(rows,extra=()):
    """Seed-first summaries per error scale of a scaled-error run (experiments 8 and 9).

    Every quantity is averaged inside a seed first: the return and the share of
    full episodes over episodes, the flip rate over all steps of the seed, and
    the flip-margin rank over all flips of the seed (undefined without flips).
    `extra` adds (name, f(rows_of_seed, steps)) summaries the same way. The safe
    scale is the largest k on the grid whose lower confidence bound still keeps
    95% of the return under the true dynamics, as declared in the protocol.
    """
    base=np.array(seed_mean(subset(rows,error_scale=0),'return_value'));levels={}
    for k in LQR_SCALES:
        r=subset(rows,error_scale=k)
        ret=np.array(seed_mean(r,'return_value'))
        full,flips,ranks=[],[],[];more={name:[] for name,_ in extra}
        for s in SEEDS:
            rs=subset(r,seed=s);n=values(rs,'flips');steps=values(rs,'steps')
            full.append(float(np.mean(values(rs,'return_value')==LQR_MAX_STEPS)))
            flips.append(float(n.sum()/steps.sum()))
            rk=values(rs,'flip_margin_rank')
            ranks.append(float(np.sum(n[n>0]*rk[n>0])/n.sum()) if n.sum() else np.nan)
            for name,summary in extra:more[name].append(summary(rs,steps))
        levels[str(k)]=dict(return_value=mean_ci(ret),difference=mean_ci(ret-base),
                            full=mean_ci(full),flip_rate=mean_ci(flips),flip_rank=mean_ci(ranks),
                            **{name:mean_ci(v) for name,v in more.items()})
    truth=levels['0']['return_value']['mean']
    k95=max([k for k in LQR_SCALES if levels[str(k)]['return_value']['low']>=.95*truth],default=0)
    return levels,k95


def lqr_extras(lqr):
    """Experiment 8: the same learned model planned with the LQR and the hand-set reference."""
    out={}
    for controller in ['lqr','handset']:
        out[controller],k95=scale_levels(subset(lqr,controller=controller))
        if controller=='lqr':out['k95']=k95
    return out


def start_extras(start):
    """Experiment 9: the LQR run of experiment 8 repeated from tilted starts.

    The condition-failure rate is over all steps of the seed like the flip rate;
    the score error is the median over episodes of the within-episode median,
    so one episode that ends after two steps cannot dominate a seed; the
    angle error and the peak angle are means over episodes, in degrees; the margin
    is the mean over episodes of the within-episode median true margin.
    """
    extra=[('fail_rate',lambda rs,steps:float(values(rs,'condition_fails').sum()/steps.sum())),
           ('score_error',lambda rs,steps:float(np.median(values(rs,'median_score_error')))),
           ('theta_error',lambda rs,steps:float(np.degrees(values(rs,'mean_theta_error').mean()))),
           ('theta_peak',lambda rs,steps:float(np.degrees(values(rs,'theta_max').mean()))),
           ('margin',lambda rs,steps:float(values(rs,'median_margin').mean()))]
    out={}
    for degrees in TILT_DEGREES:
        levels,k95=scale_levels(subset(start,tilt_deg=degrees),extra)
        out[str(degrees)]=dict(levels=levels,k95=k95)
    return out


def holm_family(grid,pairs,cart,hold,dyna,fork_per_mdp,env,margin):
    """The 13 confirmatory tests across H1-H4, adjusted together via Holm.

    CartPole holdout rows exclude steps where true or model margin equals 0
    (both pushes terminate, so the flip label is only a tie-break).
    Dyna-Q 15% - 0% and replay contrasts are post hoc and reported outside Holm.
    """
    gs,gflip,gstate=columns(grid,'seed','decision_flip','state')
    m_states=margin[:-1];low_mask=m_states<np.median(m_states)
    rate=np.array([gflip[gstate==st].mean() for st in range(24)])
    h1_obs=float((rate[low_mask].mean()-rate[~low_mask].mean())*100)
    rng_b=np.random.default_rng(0)
    h1_draws=[(rng_b.choice(rate[low_mask],low_mask.sum()).mean()-rng_b.choice(rate[~low_mask],(~low_mask).sum()).mean())*100 for _ in range(20000)]
    h1_ci=dict(mean=h1_obs,low=float(np.percentile(h1_draws,2.5)),high=float(np.percentile(h1_draws,97.5)),n=24)
    h1_p=SUMMARY['grid_extra']['state_permutation_p']
    seed,level,ld,lu=columns(pairs,'seed','requested_l1','loss_down','loss_up')
    hs,hy,hm,mm,un=columns(hold,'seed','decision_flip','true_margin','model_margin','unprivileged_score')
    keep=(hm>0)&(mm>0)
    cs,cy,cm,ce=columns(cart,'seed','decision_flip','margin','pred_mse')
    units={'pair_low':by_seed(seed,ld-lu,level==.05),'pair_high':by_seed(seed,ld-lu,level==.15),
        'cart_auc':[auc(cy[cs==s],-cm[cs==s])-auc(cy[cs==s],ce[cs==s]) for s in SEEDS],
        'holdout_gap':[auc(hy[(hs==s)&keep],-hm[(hs==s)&keep])-auc(hy[(hs==s)&keep],un[(hs==s)&keep]) for s in SEEDS],
        'holdout_minus_box':by_seed(hs,hy,keep)*100-by_seed(cs,cy)*100,'fork':fork_per_mdp}
    estimates={k:mean_ci(x) for k,x in units.items()};estimates['fork']=SUMMARY['fork_difference']
    raw={k:p_value(x) for k,x in units.items()}
    estimates['h1_flip']=h1_ci;raw['h1_flip']=h1_p
    for k in ('d35_q','d15_q','d0_q'):
        estimates[k]=dyna['contrasts'][k]['final'];raw[k]=dyna['contrasts'][k]['final_p']
        estimates[k+'_curve']=dyna['contrasts'][k]['curve'];raw[k+'_curve']=dyna['contrasts'][k]['curve_p']
    adjusted=holm(raw)
    return {k:dict(estimate=estimates[k],p=raw[k],p_holm=adjusted[k]) for k in raw}


def analyze(report=None):
    grid=read_csv('exp1_gridworld_results.csv'); pairs=read_csv('exp1_matched_pairs.csv')
    cart=read_csv('exp2_cartpole_results.csv'); roll=read_csv('exp2_cartpole_rollouts.csv')
    base=read_csv('exp3_baseline_results.csv')
    SUMMARY['seeds']=len(SEEDS)
    SUMMARY['grid_rows']=len(grid); SUMMARY['pair_rows']=len(pairs)
    SUMMARY['cart_rows']=len(cart)
    SUMMARY['grid_flip']=mean_ci(seed_mean(grid,'decision_flip'))
    SUMMARY['grid_strict_flip']=mean_ci(seed_mean(grid,'strict_flip'))
    SUMMARY['pair_l1_min']=float(values(pairs,'l1_down').min())
    SUMMARY['pair_l1_max']=float(values(pairs,'l1_down').max())
    SUMMARY['pair_max_l1_mismatch']=float(np.max(abs(values(pairs,'l1_down')-values(pairs,'l1_up'))))
    # Realized L1 saturates against the successor probabilities; report the ceiling.
    SUMMARY['pair_l1_achieved']={str(m):float(values(subset(pairs,requested_l1=m),'l1_down').mean())
                                 for m in MAGNITUDES}
    for metric in ['loss','flip','strict_flip']:
        for side in ['down','up']:
            SUMMARY['pair_'+metric+'_'+side]=mean_ci(seed_mean(pairs,metric+'_'+side))
        SUMMARY['pair_'+metric+'_difference']=mean_ci(np.array(seed_mean(pairs,metric+'_down'))-seed_mean(pairs,metric+'_up'))

    env=make_choice_gridworld();v,q,pi=value_iteration(env);margin=compute_action_margin(q)
    near,far,auc_margin,auc_mse=[],[],[],[]
    for seed in SEEDS:
        r=subset(cart,seed=seed);m=values(r,'margin');y=values(r,'decision_flip');e=values(r,'pred_mse')
        threshold=np.quantile(m,.3)
        near.append(y[m<threshold].mean());far.append(y[m>=threshold].mean())
        auc_margin.append(auc(y,-m));auc_mse.append(auc(y,e))
    SUMMARY['cart_flips_total']=int(values(cart,'decision_flip').sum())
    SUMMARY['cart_seeds_with_auc']=int(np.isfinite(auc_margin).sum())
    for name,data in [('cart_near',near),('cart_far',far),('cart_auc_margin',auc_margin),
                      ('cart_auc_mse',auc_mse),('cart_mse',seed_mean(cart,'pred_mse'))]:
        SUMMARY[name]=mean_ci(data)
    SUMMARY['cart_near_far_difference']=mean_ci(np.array(near)-far)
    SUMMARY['cart_auc_difference']=mean_ci(np.array(auc_margin)-auc_mse)
    for policy in ['reference','learned_model']:
        SUMMARY['cart_return_'+policy]=mean_ci(seed_mean(subset(roll,policy=policy),'return_value'))
    SUMMARY['cart_return_difference']=mean_ci(np.array(seed_mean(subset(roll,policy='learned_model'),'return_value'))-seed_mean(subset(roll,policy='reference'),'return_value'))

    for name,noise,_ in BASELINE_LABELS:
        arr=np.array([values(subset(base,algorithm=name,noise_level=noise,seed=s),'greedy_return') for s in SEEDS])
        SUMMARY[f'baseline_{name}_{noise}']=mean_ci(arr[:,-1])
    qfinal=values(subset(base,algorithm='Q-learning',noise_level=0.,real_steps=5000),'greedy_return')
    for noise in [0.,.15,.35]:
        d=values(subset(base,algorithm='Dyna-Q',noise_level=noise,real_steps=5000),'greedy_return')
        SUMMARY[f'baseline_difference_{noise}']=mean_ci(d-qfinal)
    SUMMARY['grid_margin_min']=float(margin[:-1].min())
    SUMMARY['grid_margin_median']=float(np.median(margin[:-1]))
    SUMMARY['grid_tied_states']=int((margin[:-1]<1e-9).sum())

    fork=read_csv('exp4_fork_matched_pairs.csv')
    fork_ids=sorted({int(r['mdp_id']) for r in fork})
    fork_per_mdp=[float(values(subset(fork,mdp_id=i),'repair_difference').mean()) for i in fork_ids]
    SUMMARY['fork_mdps']=len(fork_ids); SUMMARY['fork_pairs']=len(fork)
    SUMMARY['fork_difference']=cluster_bootstrap_ci(fork_per_mdp)
    SUMMARY['fork_difference_t']=mean_ci(fork_per_mdp)
    SUMMARY['fork_positive_mdps']=int(sum(1 for x in fork_per_mdp if x>1e-12))
    # Severity is matched by construction; record the residual so the claim is checked.
    SUMMARY['fork_max_l1_mismatch']=float(np.max(abs(values(fork,'l1_closing')-values(fork,'l1_opening'))))
    SUMMARY['fork_changed_pairs']=int((abs(values(fork,'repair_difference'))>1e-12).sum())
    for label,flag in [('greedy',1),('rival',0)]:
        rows_=subset(fork,is_greedy_action=flag)
        per=[float(values(subset(rows_,mdp_id=i),'repair_difference').mean()) for i in fork_ids]
        SUMMARY[f'fork_difference_{label}']=cluster_bootstrap_ci(per)

    law=read_csv('exp7_first_order_law.csv')
    pred=values(law,'predicted_shift'); meas=values(law,'measured_shift')
    ratio=values(law,'fraction_of_critical'); flip=values(law,'decision_flip')
    SUMMARY['law_rows']=len(law)
    SUMMARY['law_states']=len({int(r['state']) for r in law})
    SUMMARY['law_correlation']=float(np.corrcoef(pred,meas)[0,1])
    SUMMARY['law_median_relative_residual']=float(np.median(values(law,'relative_residual')))
    SUMMARY['law_median_corrected_residual']=float(np.median(values(law,'corrected_relative_residual')))
    SUMMARY['law_corrected_correlation']=float(np.corrcoef(values(law,'corrected_shift'),meas)[0,1])
    SUMMARY['law_max_abs_residual']=float(np.max(abs(meas-pred)))
    SUMMARY['law_threshold_agreement']=float(np.mean(values(law,'predicted_flip')==flip))
    SUMMARY['law_threshold_agreement_naive']=float(np.mean(values(law,'naive_predicted_flip')==flip))
    SUMMARY['law_flip_below']=float(flip[ratio<.9].mean())
    SUMMARY['law_flip_above']=float(flip[ratio>1.1].mean())
    naive_ratio=values(law,'fraction_of_naive_critical')
    SUMMARY['law_flip_above_naive']=float(flip[naive_ratio>1.1].mean())
    # The margin, not the action value, is what decides: it needs the rival term.
    margin_meas=values(law,'measured_margin_shift')
    SUMMARY['law_margin_correlation']=float(np.corrcoef(values(law,'predicted_margin_shift'),margin_meas)[0,1])
    SUMMARY['law_margin_correlation_naive']=float(np.corrcoef(pred,margin_meas)[0,1])
    SUMMARY['law_margin_residual']=float(np.median(
        abs(margin_meas-values(law,'predicted_margin_shift'))
        /np.maximum(abs(values(law,'predicted_margin_shift')),1e-12)))
    SUMMARY['law_margin_residual_naive']=float(np.median(
        abs(margin_meas-pred)/np.maximum(abs(pred),1e-12)))

    hold=read_csv('exp6_cartpole_holdout.csv')
    SUMMARY['holdout_states']=len(hold)
    SUMMARY['holdout_flips']=int(values(hold,'decision_flip').sum())
    SUMMARY['holdout_prevalence']=mean_ci([float(values(subset(hold,seed=s),'decision_flip').mean())
                                           for s in SEEDS])
    # Privileged scores need the reference the model is meant to replace;
    # unprivileged ones use only what a deployed agent already holds.
    HOLDOUT_SCORES={'true_margin':-1,'model_margin':-1,'sigma_dyn':1,'unprivileged_score':1}
    SUMMARY['holdout_auroc']={}
    for name,sign in HOLDOUT_SCORES.items():
        per=[auc(values(subset(hold,seed=s),'decision_flip'),
                 sign*values(subset(hold,seed=s),name)) for s in SEEDS]
        SUMMARY['holdout_auroc'][name]=mean_ci(per)
    SUMMARY['holdout_auroc_gap']=mean_ci(
        [auc(values(subset(hold,seed=s),'decision_flip'),-values(subset(hold,seed=s),'true_margin'))
         - auc(values(subset(hold,seed=s),'decision_flip'),values(subset(hold,seed=s),'unprivileged_score'))
         for s in SEEDS])

    mj=read_csv('exp5_mujoco_signal_audit.csv')
    SUMMARY['mujoco_cells']=len(mj)
    SUMMARY['mujoco_hosts']=sorted({r['env_id'] for r in mj})
    SUMMARY['mujoco_delta2_negative']=int(sum(1 for r in mj if float(r['delta2_mean'])<0))
    SUMMARY['mujoco_delta2_resolved']=int(sum(1 for r in mj if float(r['delta2_high'])<0))
    SUMMARY['mujoco_delta1_negative']=int(sum(1 for r in mj if float(r['delta1_mean'])<0))
    SUMMARY['mujoco_delta2_range']=[float(min(float(r['delta2_mean']) for r in mj)),
                                    float(max(float(r['delta2_mean']) for r in mj))]
    # The three-tier claim: each error type is ranked best by its own signal.
    SUMMARY['mujoco_best_signal']={}
    for label in ['y_A','y_B','y_C']:
        wins={}
        for r in mj:
            best=max(['sigma_dyn','sigma_Q','sigma_grad_aQ','S_cont','disag_A'],
                     key=lambda s:float(r[f'rho_{s}_{label}']))
            wins[best]=wins.get(best,0)+1
        SUMMARY['mujoco_best_signal'][label]=wins
    SUMMARY['mujoco_rho_mean']={s:{l:float(np.mean([float(r[f'rho_{s}_{l}']) for r in mj]))
                                   for l in ['y_A','y_B','y_C']}
                                for s in ['sigma_dyn','sigma_Q','sigma_grad_aQ','S_cont','disag_A']}

    # Added after the defence rehearsal. Each is a recomputation from the same
    # CSVs or frozen evidence; none reruns an experiment.
    optimal=expected_discounted_return(env,pi)
    SUMMARY['grid_extra']=grid_extras(grid,env,pi,margin)
    SUMMARY['pair_extra']=pair_extras(pairs,env,v,pi,optimal)
    SUMMARY['cart_extra']=cart_extras(cart,hold,roll)
    SUMMARY['dyna']=dyna_extras(base)
    SUMMARY['fork_extra']=fork_extras(fork,fork_ids)
    SUMMARY['law_extra']=law_extras(law,env,v,q,pi,margin)
    SUMMARY['mujoco_extra']=mujoco_extras(mj)
    SUMMARY['holm']=holm_family(grid,pairs,cart,hold,SUMMARY['dyna'],fork_per_mdp,env,margin)
    lqr=read_csv('exp8_cartpole_lqr.csv')
    SUMMARY['lqr']=lqr_extras(lqr)
    start=read_csv('exp9_cartpole_start.csv')
    SUMMARY['start']=start_extras(start)
    # Diagnostic: e_Q at beta=10, 9 deg restricted to episodes still reaching 500 steps.
    s9_b10=[r for r in start if int(r['tilt_deg'])==9 and int(r['error_scale'])==10]
    s9_500=[r for r in s9_b10 if float(r['return_value'])==LQR_MAX_STEPS]
    per_seed_500=[float(np.median([float(r['median_score_error']) for r in s9_500 if int(r['seed'])==sd]))
                  for sd in SEEDS if any(int(r['seed'])==sd for r in s9_500)]
    SUMMARY['start_nine_ten_full_count']=len(s9_500)
    SUMMARY['start_nine_ten_full_eq']=float(np.mean(per_seed_500))

    plot_results.make_all(Context(grid=grid,pairs=pairs,cart=cart,roll=roll,base=base,
        fork=fork,fork_ids=fork_ids,fork_per_mdp=fork_per_mdp,mj=mj,hold=hold,lqr=lqr,start=start,
        env=env,v=v,q=q,pi=pi,margin=margin,summary=SUMMARY,
        summary_series=dict(auc_margin=auc_margin,auc_mse=auc_mse),
        episodes=len(subset(roll,seed=SEEDS[0],policy='reference')),
        optimal_return=float(base[0]['optimal_return'])),report)

    (ROOT/'results'/'summary.json').write_text(json.dumps(SUMMARY,indent=2,allow_nan=False)+'\n')
    if report:
        export(report)
    print(json.dumps(SUMMARY,indent=2))


# The report writes decimals with a comma, so the macros must too.
def vn(x,precision):
    text=f'{x:.{precision}f}'.replace('.',',')
    if text.startswith('-') and not text.strip('-0,'):return text[1:]
    # A real minus sign that works in text and in math mode alike.
    return '\\ensuremath{-}'+text[1:] if text.startswith('-') else text
# Counts grouped with a dot, matching the Vietnamese convention used in the report.
def grouped(n):return f'{n:,}'.replace(',','.')
def sci(x,digits=1):
    mantissa,exponent=f'{x:.{digits}e}'.split('e')
    return mantissa.replace('.',',')+'\\times10^{'+str(int(exponent))+'}'
def interval(d,scale,precision):
    return vn(d['mean']*scale,precision),'['+vn(d['low']*scale,precision)+'; '+vn(d['high']*scale,precision)+']'
def newcommand(macro,text):return '\\newcommand{\\'+macro+'}{'+text+'}'


def committee_macros():
    """Macros for the numbers added after the defence rehearsal."""
    S=SUMMARY;G,P,C,D=S['grid_extra'],S['pair_extra'],S['cart_extra'],S['dyna']
    F,L,M=S['fork_extra'],S['law_extra'],S['mujoco_extra'];R=C['rollout'];K=D['contrasts']
    intervals=[('GridSeedDiff',G['seed_flip_difference'],1,4),('GridSeedDiffPct',G['seed_flip_difference'],100,2),
        ('PairDiffLow',P['by_level']['0.05']['difference'],1,6),('PairDiffHigh',P['by_level']['0.15']['difference'],1,6),
        ('PairDiffEqual',P['equal_weight_difference'],1,6),
        ('PairNearGoalLow',P['near_goal_excluded']['0.05'],1,6),('PairNearGoalHigh',P['near_goal_excluded']['0.15'],1,6),
        ('CartAucNull',C['null_auc'],1,3),('CartAucEligible',C['eligible_auc'],1,3),('CartAucQerr',C['q_error_auc'],1,3),
        ('CartPrevBox',C['box_prevalence'],1,3),('HoldoutMinusBox',C['holdout_minus_box'],1,2),
        ('HoldoutModelAuc',C['holdout_model_auc'],1,3),('HoldoutSigmaMinusCombined',C['holdout_sigma_minus_combined'],1,3),
        ('HoldoutFiltPrivAuc',C['holdout_kept_auroc']['true_margin'],1,3),
        ('HoldoutFiltModelAuc',C['holdout_kept_auroc']['model_margin'],1,3),
        ('HoldoutFiltSigmaAuc',C['holdout_kept_auroc']['sigma_dyn'],1,3),
        ('HoldoutFiltUnprivAuc',C['holdout_kept_auroc']['unprivileged_score'],1,3),
        ('HoldoutFiltGap',C['holdout_kept_gap'],1,3),
        ('HoldoutFiltMinusBox',C['holdout_kept_minus_box'],1,2),
        ('HoldoutFiltSigmaMinusSm',C['holdout_kept_sigma_minus_sm'],1,3),
        ('HoldoutFiltSigmaMinusMhat',C['holdout_kept_sigma_minus_mhat'],1,3),
        ('HoldoutTrueOnlySm',C['holdout_kept_true_only_sm'],1,3),
        ('HoldoutTrueOnlySigma',C['holdout_kept_true_only_sigma'],1,3),
        ('HoldoutTrueOnlyDiff',C['holdout_kept_true_only_sigma_minus_sm'],1,3),
        ('GridLossBootLow',G['loss_state_bootstrap']['0.05'],1e3,2),
        ('GridLossBootMid',G['loss_state_bootstrap']['0.15'],1e3,2),
        ('GridLossBootHigh',G['loss_state_bootstrap']['0.35'],1e3,2),
        ('GridLossBootMax',G['loss_state_bootstrap']['0.7'],1e3,2),
        ('PairExactBootLow',P['exact_state_bootstrap']['0.05'],1e3,3),
        ('PairExactBootHigh',P['exact_state_bootstrap']['0.15'],1e3,3),
        ('DynaFifteenVsZero',K['d15_d0']['final'],1,2),('DynaThirtyFiveVsZero',K['d35_d0']['final'],1,2),
        ('DynaZeroVsQCurve',K['d0_q']['curve'],1,2),('DynaFifteenVsQCurve',K['d15_q']['curve'],1,2),
        ('DynaFifteenVsQLastTen',K['d15_q']['last10'],1,2),('DynaFifteenVsZeroCurve',K['d15_d0']['curve'],1,2),
        ('DynaFifteenVsZeroLastTen',K['d15_d0']['last10'],1,2),
        ('DynaThirtyFiveVsFifteen',K['d35_d15']['final'],1,2),('DynaThirtyFiveVsFifteenCurve',K['d35_d15']['curve'],1,2),
        ('DynaZeroVsQAtOne',D['d0_q_at']['1000'],1,2),('DynaZeroVsQAtTwo',D['d0_q_at']['2000'],1,2),
        ('DynaZeroVsQAtThree',D['d0_q_at']['3000'],1,2),
        ('DynaZeroVsQAtThreeHundred',D['d0_q_at']['300'],1,2),('DynaZeroVsQAtFiveHundred',D['d0_q_at']['500'],1,2),
        ('DynaZeroVsQFinal',K['d0_q']['final'],1,2),('DynaThirtyFiveVsZeroCurve',K['d35_d0']['curve'],1,2),
        ('ReplayVsQCurve',K['replay_q']['curve'],1,2),('ReplayVsQFinal',K['replay_q']['final'],1,2),
        ('DynaZeroVsReplayCurve',K['d0_replay']['curve'],1,2),
        ('ReplayMatchedVsQCurve',D['levels']['Q-replay-matched_0.0']['curve_vs_q'],1,2),
        ('DynaZeroMatchedVsQCurve',D['levels']['Dyna-Q-matched_0.0']['curve_vs_q'],1,2),
        ('DynaThirtyFiveMatchedVsQCurve',D['levels']['Dyna-Q-matched_0.35']['curve_vs_q'],1,2),
        ('ForkGreedy',S['fork_difference_greedy'],1,5),('ForkRival',S['fork_difference_rival'],1,5)]
    scalars=[('GridStateBootLowPct',G['state_bootstrap']['low']*100,1),('GridStateBootHighPct',G['state_bootstrap']['high']*100,1),('HoldoutPrevPooled',SUMMARY['holdout_flips']/SUMMARY['holdout_states']*100,3),
        ('HoldoutEpLenMean',C['holdout_ep_len_mean'],1),
        ('HoldoutDroppedPct',C['holdout_dropped_pct'],2),
        ('HoldoutFiltPrevPooled',C['holdout_kept_prev_pooled'],3),
        ('StartNineTenFullEq',S['start_nine_ten_full_eq'],3),('GridStateBootLow',G['state_bootstrap']['low'],3),('GridStateBootHigh',G['state_bootstrap']['high'],3),
        ('GridStateSpearman',G['state_spearman'],2),('GridStatePermP',G['state_permutation_p'],4),
        ('GridOptimalReturn',G['optimal_return'],4),('GridLossShareNoFlip',G['loss_share_no_flip'],1),
        ('GridLossShareNearGoal',G['loss_share_near_goal'],1),('GridOriginFlipLoss',G['origin_flip_loss'],4),
        ('GridOriginShareNarrowLow',G['origin_share_low_level']['narrow'],0),('GridOriginShareWideLow',G['origin_share_low_level']['wide'],0),('GridNoGoalWideLarger',G['no_goal_wide_larger'],0),('GridFlipHighMax',G['flip_wide_max'],2),
        ('PairExactDiff',P['exact']['difference'],6),('PairExactLow',P['exact']['by_level']['0.05'],6),
        ('PairExactHigh',P['exact']['by_level']['0.15'],6),('PairExactFlipDown',P['exact']['flip_down'],3),
        ('PairLossDownRelJ',P['loss_down_relative_percent'],3),('PairOriginShareDown',P['exact']['origin_share_down'],1),
        ('PairOriginShareUp',P['exact']['origin_share_up'],1),
        ('GridExtremeLow',P['extreme']['0.05'],6),('GridExtremeHigh',P['extreme']['0.15'],6),
        ('CartEligibleShare',C['eligible_share'],1),('CartFlipMaxMargin',C['flip_max_margin'],3),
        ('CartMarginPThirty',C['margin_p30'],2),('CartFlipMaxPercentile',C['flip_max_percentile'],2),
        ('HoldoutMedianMargin',C['holdout_median_margin'],2),('CartMedianMargin',C['box_median_margin'],2),
        ('HoldoutBelowPThirty',C['holdout_below_p30'],1),('HoldoutNearRate',C['holdout_near_rate'],2),
        ('CartPower',R['power'],2),('CartMDE',R['mde'],2),('CartVarWithin',R['var_within'],1),
        ('CartVarBetween',R['var_between'],1),('CartICC',R['icc'],3),
        ('DynaFifteenWilcoxonP',D['d15_q_wilcoxon_p'],3),('DynaFifteenVsZeroHolmP',D['final_p_holm']['d15_d0'],2),
        ('DynaThirtyFiveMatchedFinal',D['levels']['Dyna-Q-matched_0.35']['final']['mean'],2),
        ('DynaPower',D['d15_q_power'],2),('BaselineOptimal',D['optimal_return'],3),
        ('PmixJThirtyFive',D['mixture']['0.35']['J'],3),('PmixJTwentyNine',D['mixture']['0.29']['J'],3),
        ('DynaNoisyUpdateShareFifteen',D['noisy_update_share']['0.15'],3),
        ('DynaNoisyUpdateShareThirtyFive',D['noisy_update_share']['0.35'],2),
        ('LawKappaGcStar',L['kappa_gc_star'],3),('LawKappaGcRival',L['kappa_gc_rival'],3),
        ('LawKappaValue',L['kappa_value'],3),('LawKappaMedian',L['kappa_median'],3),
        ('LawGcRivalMax',L['gc_rival_max'],3),('LawTcritFourThreeNaive',L['tcrit_43_runner_up'],3),
        ('LawTcritFourThreeMin',L['tcrit_43_min'],3),('LawMinTcritNoFlip',L['min_tcrit_no_flip'],3),
        ('LawKappaRatioMin',L['kappa_ratio_min'],2),('LawTrivialAccuracy',L['trivial_accuracy'],1),
        ('LawFlippableAgreement',L['flippable_agreement'],1),('LawSimLemmaBound',L['sim_lemma_bound'],2),
        ('LawMarginMax',L['margin_max'],2),
        ('MujocoRhoDisag',M['rho_y_A']['disag_A'],3),('MujocoRhoSigmaDyn',M['rho_y_A']['sigma_dyn'],3),
        ('MujocoRhoSigmaQ',M['rho_y_A']['sigma_Q'],3),('MujocoRhoScont',M['rho_y_A']['S_cont'],3),
        ('MujocoRhoInvCurv',M['rho_y_A']['inv_curv'],3),('MujocoRhoRandom',M['rho_y_A']['random'],3),
        ('MujocoReturnSpearman',M['return_spearman'],2),('MujocoReturnSpearmanP',M['return_spearman_p'],2),
        ('MujocoBestDeltaTwo',M['best_delta2'],3)]
    counts=[('GridFlipStates',G['flip_states']),
        ('HoldoutDropped',C['holdout_dropped']),('HoldoutDroppedTrue',C['holdout_dropped_true']),
        ('HoldoutDroppedModel',C['holdout_dropped_model']),('HoldoutDroppedFlips',C['holdout_dropped_flips']),
        ('HoldoutKeptN',C['holdout_kept_n']),('HoldoutKeptFlips',C['holdout_kept_flips']),
        ('HoldoutEpLenFull',C['holdout_ep_len_full']),
        ('StartNineTenFullCount',S['start_nine_ten_full_count']),('PairDistinct',P['distinct_interventions']),
        ('PairObserved',P['observed_interventions']),('CartSeedsNeeded',R['seeds_needed_20']),
        ('CartSeedsNeededHundred',R['seeds_needed_100']),('CartReturnRefMax',round(R['reference_max'])),
        ('CartReturnRefMin',round(R['reference_min'])),('DynaSeedsNeeded',D['d15_q_seeds_needed']),
        ('PmixPolicyDiff',D['mixture']['0.35']['policy_difference']),
        ('ForkGreedyMdpsNonzero',F['greedy_mdps_nonzero']),('ForkOpeningFlips',F['opening_flips']),
        ('ForkRivalRows',F['rival_rows']),('ForkGreedyNonzeroPairs',F['greedy_nonzero_pairs']),
        ('ForkGreedyNegativePairs',F['greedy_negative_pairs']),
        ('LawKappaLowStates',L['kappa_below_015']),('LawKappaBelowPointThree',L['kappa_below_03']),
        ('LawTcritRivalStates',L['binding_rival_states']),('LawTP',L['tp']),('LawTN',L['tn']),('LawFN',L['fn']),
        ('LawAboveRows',L['above_rows']),('LawSMValidRows',L['sherman_morrison_rows']),
        ('LawResidualFactor',round(L['residual_factor'])),
        ('MujocoDeltaOneNeg',M['delta1_negative']),('MujocoDeltaOneResolved',M['delta1_resolved']),
        ('MujocoDeltaOneAboveZero',M['delta1_above_zero']),('MujocoDeltaThreeResolved',M['delta3_resolved']),
        ('MujocoDisagWins',M['disag_wins']),('MujocoBonfDeltaTwo',M['bonferroni']['delta2']),
        ('MujocoBonfDeltaOne',M['bonferroni']['delta1']),('MujocoBestReturn',round(M['best_return'])),
        ('MujocoScontWorseThanGrad',M['scont_worse_than_grad'])]
    texts=[('PairExactDiffRelJ',sci(P['exact']['relative_to_optimal'])),('PairMaxMismatch',sci(S['pair_max_l1_mismatch'])),
        ('ForkMaxMismatch',sci(S['fork_max_l1_mismatch'])),('LawSMMaxErr',sci(L['sherman_morrison_max_error'])),
        ('MujocoBestCell',M['best_cell'])]
    tex=[]
    for macro,d,scale,precision in intervals:
        point,ci=interval(d,scale,precision);tex+=[newcommand(macro,point),newcommand(macro+'CI',ci)]
    tex+=[newcommand(macro,vn(x,precision)) for macro,x,precision in scalars]
    tex+=[newcommand(macro,grouped(int(n))) for macro,n in counts]
    tex+=[newcommand(macro,text) for macro,text in texts]
    return tex


def lqr_macros():
    """Macros for experiment 8, named after the error scale they describe."""
    L=SUMMARY['lqr'];A,H=L['lqr'],L['handset']
    words={'1':'One','3':'Three','10':'Ten','30':'Thirty','100':'Hundred','300':'ThreeHundred','1000':'Thousand'}
    tex=[newcommand('LqrReturnTruth',vn(A['0']['return_value']['mean'],1)),
         newcommand('HandsetReturnTruth',vn(H['0']['return_value']['mean'],1)),
         newcommand('LqrSafeScale',grouped(L['k95'])),newcommand('LqrScaleMax',grouped(max(LQR_SCALES))),
         newcommand('LqrEpisodes',grouped(len(SEEDS)*LQR_EPISODES))]
    for k,word in words.items():
        a,h=A[k],H[k]
        for macro,d,precision in [('LqrReturn'+word,a['return_value'],1),('LqrDiff'+word,a['difference'],2),
                                  ('HandsetReturn'+word,h['return_value'],1),('HandsetDiff'+word,h['difference'],2)]:
            point,ci=interval(d,1,precision);tex+=[newcommand(macro,point),newcommand(macro+'CI',ci)]
        tex+=[newcommand('LqrFull'+word,vn(a['full']['mean']*100,1)),
              newcommand('LqrFlip'+word,vn(a['flip_rate']['mean']*100,2)),
              newcommand('LqrRank'+word,vn(a['flip_rank']['mean'],1)),
              newcommand('HandsetFull'+word,vn(h['full']['mean']*100,1)),
              newcommand('HandsetFlip'+word,vn(h['flip_rate']['mean']*100,2)),
              newcommand('HandsetRank'+word,vn(h['flip_rank']['mean'],1))]
    return tex


def start_macros():
    """Macros for experiment 9: Start<Quantity><Scale>Tilt<Degrees>, plus the safe scale per tilt."""
    T=SUMMARY['start']
    scale_words={'0':'Truth','1':'One','3':'Three','10':'Ten','30':'Thirty','100':'Hundred','300':'ThreeHundred','1000':'Thousand'}
    tilt_words={'0':'Zero','3':'Three','6':'Six','9':'Nine'}
    tex=[newcommand('StartEpisodes',grouped(len(SEEDS)*LQR_EPISODES)),
         newcommand('StartRows',grouped(len(SEEDS)*LQR_EPISODES*len(LQR_SCALES)*len(TILT_DEGREES))),
         newcommand('StartTiltMax',grouped(max(TILT_DEGREES)))]
    for degrees,tilt in tilt_words.items():
        tex.append(newcommand('StartSafeScaleTilt'+tilt,grouped(T[degrees]['k95'])))
        for k,word in scale_words.items():
            a=T[degrees]['levels'][k];suffix=word+'Tilt'+tilt
            point,ci=interval(a['return_value'],1,1)
            tex+=[newcommand('StartReturn'+suffix,point),newcommand('StartReturn'+suffix+'CI',ci),
                  newcommand('StartFull'+suffix,vn(a['full']['mean']*100,1)),
                  newcommand('StartFlip'+suffix,vn(a['flip_rate']['mean']*100,2)),
                  newcommand('StartFail'+suffix,vn(a['fail_rate']['mean']*100,2)),
                  newcommand('StartScoreErr'+suffix,vn(a['score_error']['mean'],4 if k=='1' else 3)),
                  newcommand('StartThetaErr'+suffix,vn(a['theta_error']['mean'],3)),
                  newcommand('StartPeak'+suffix,vn(a['theta_peak']['mean'],1)),
                  newcommand('StartMargin'+suffix,vn(a['margin']['mean'],3))]
            if k!='0':
                tex.append(newcommand('StartRank'+suffix,vn(a['flip_rank']['mean'],1)))
    return tex


COLUMN_TOKEN=re.compile(r'(?:>\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})?(?:[lrc]|p\{[^}]*\})')
def _ruled(line):
    """One table row in the faculty's fully ruled style: booktabs rules become \\hline."""
    line=re.sub(r'\\cmidrule\(lr\)\{(\d+-\d+)\}',r'\\cline{\1}',line)
    line=re.sub(r'\\multicolumn\{(\d+)\}\{l\}',r'\\multicolumn{\1}{|l|}',line)
    line=re.sub(r'\\multicolumn\{(\d+)\}\{c\}',r'\\multicolumn{\1}{c|}',line)
    return line+r'\hline' if line.rstrip().endswith(r'\\') else line
def tabular(spec,header,body,colsep=None):
    """A fully ruled table (|c|c|...| with \\hline after every row), matching the faculty template.
    colsep tightens column padding inside the float only."""
    cols=COLUMN_TOKEN.findall(spec);ruled='|'+'|'.join(cols)+'|'
    lines=[r'\renewcommand{\arraystretch}{1.2}']+([f'\\setlength{{\\tabcolsep}}{{{colsep}}}'] if colsep else [])
    rows=[_ruled(x) for x in header+body if x.strip()!=r'\addlinespace']
    lines+=[f'\\begin{{tabular}}{{{ruled}}}\\hline',*rows,r'\end{tabular}']
    return '\n'.join(lines)+'\n'
# Tables are typeset in text mode, so a negative number gets a true minus sign.
def tn(x,precision):
    return vn(x,precision)
def tci(d,precision,scale=1):return f"[{tn(d['low']*scale,precision)}; {tn(d['high']*scale,precision)}]"
# Each line is braced: a bare '[' after a row break would be read as a vertical skip.
def stack(*lines,align='c'):
    return f'\\begin{{tabular}}[c]{{@{{}}{align}@{{}}}}'+r' \\ '.join('{'+x+'}' for x in lines)+'\\end{tabular}'
def tcell(d,precision,scale=1):return stack(tn(d['mean']*scale,precision),tci(d,precision,scale))
def tsd(d,scale=1):
    """Seed SD recovered exactly from a mean_ci t-interval: half-width * sqrt(n) / t(.975, n-1)."""
    n=d.get('n') or len(SEEDS);return (d['high']-d['low'])/2*np.sqrt(n)/student_t.ppf(.975,n-1)*scale
def tcellsd(d,precision,scale=1):
    return stack(tn(d['mean']*scale,precision)+r' $\pm$ '+tn(tsd(d,scale),precision),tci(d,precision,scale))


def tables():
    """Every committee table, written from SUMMARY only and sized for the text width."""
    S=SUMMARY;G,P,M,D=S['grid_extra'],S['pair_extra'],S['mujoco_extra'],S['dyna'];out={}
    out['grid_level_table']=tabular('lrrrrr',[
        r' & \multicolumn{3}{c}{Đổi hành động (\%)} & \multicolumn{2}{c}{Tổn thất ($\times10^{-3}$)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}',
        r'Mức $L_1$ & margin thấp & margin cao & '+stack(r'Hiệu thấp $-$ cao',r'TB $\pm$ SD [CI 95\%]')+r' & margin thấp & margin cao \\'],
        [f"{vn(m,2)} & {tn(d['flip_narrow']['mean'],2)} & {tn(d['flip_wide']['mean'],2)} & "
         f"{tcellsd(d['flip_difference'],2)} & "
         f"{tn(d['loss_narrow']['mean']*1e3,2)} & {tn(d['loss_wide']['mean']*1e3,2)} \\\\"
         for m,d in zip(MAGNITUDES,G['by_level'].values())],colsep='4pt')
    out['pair_level_table']=tabular('rrrrrrr',[' & '.join([stack('Mức','yêu cầu'),stack('$L_1$','thực tế'),
        stack('Đổi hành động',r'nhánh âm (\%)'),stack('Tổn thất','nhánh âm',r'($\times10^{-3}$)'),stack('Tổn thất','nhánh dương',r'($\times10^{-3}$)'),
        stack(r'Hiệu âm $-$ dương',r'($\times10^{-3}$)',r'TB $\pm$ SD [CI 95\%]'),stack('Số seed','$>0$')])+r' \\'],
        [f"{vn(m,2)} & {vn(d['l1'],2)} & {tn(d['flip_down']['mean'],2)} & {tn(d['loss_down']['mean']*1e3,2)} & "
         f"{tn(d['loss_up']['mean']*1e3,2)} & {tcellsd(d['difference'],2,1e3)} & {d['positive_seeds']}/{len(SEEDS)} \\\\"
         for m,d in zip(MAGNITUDES,P['by_level'].values())],colsep='3pt')
    # Final checkpoint and whole-curve mean, each with its paired contrast against Q-learning.
    def baseline_row(name,noise,label):
        d=D['levels'][f'{name}_{noise}'];versus=[d['final_vs_q'],d['curve_vs_q']]
        cells=[tcellsd(d['final'],2),'--' if name=='Q-learning' else tcell(versus[0],2),
               tcellsd(d['curve'],2),'--' if name=='Q-learning' else tcell(versus[1],2)]
        return label.replace('không thêm nhiễu','nhiễu 0%').replace('%',r'\%')+' & '+' & '.join(cells)+r' \\'
    group=lambda text:f"\\multicolumn{{5}}{{l}}{{\\textit{{{text}}}}} \\\\"
    out['baseline_table']=tabular('lrrrr',[' & '.join(['Phương pháp',stack('Bước cuối',r'TB $\pm$ SD [CI]'),
        stack('Bước cuối: hiệu','với Q-learning'),stack('Cả đường cong',r'TB $\pm$ SD [CI]'),
        stack('Cả đường cong:','hiệu với Q-learning')])+r' \\'],
        [group(r'Tốc độ học $\alpha=0{,}15$')]+[baseline_row(*x) for x in BASELINE_LABELS]
        +[group(r'Tốc độ học chia 6, $\alpha=0{,}025$ (kiểm tra bổ sung)')]+[baseline_row(*x) for x in MATCHED_LABELS],colsep='3pt')
    # (key, hyp, label, precision, scale)
    claims=[('h1_flip','H1',r'GridWorld: đổi hành động, thấp $-$ cao (đpt, hoán vị)',2,1),
        ('pair_low','H2',r'Cặp phản chiếu, $L_1=0{,}05$: âm $-$ dương ($\times10^{-3}$)',2,1e3),
        ('pair_high','H2',r'Cặp phản chiếu, $L_1=0{,}15$: âm $-$ dương ($\times10^{-3}$)',2,1e3),
        ('fork','H2',r'Fork-MDP: thu hẹp $-$ nới rộng ($\times10^{-3}$)',2,1e3),
        ('cart_auc','H3',r'CartPole (đều): AUROC $-m$ trừ MSE',3,1),
        ('holdout_gap','H3',r'CartPole (quỹ đạo, lọc kết thúc): $-m$ trừ $S_{\mathrm m}$',3,1),
        ('holdout_minus_box','H3',r'CartPole (lọc kết thúc): đổi hành động, quỹ đạo $-$ đều (đpt)',2,1),
        ('d35_q','H4',r'Dyna-Q 35\% $-$ Q-learning, bước cuối',2,1),
        ('d15_q','H4',r'Dyna-Q 15\% $-$ Q-learning, bước cuối',2,1),
        ('d0_q','H4',r'Dyna-Q 0\% $-$ Q-learning, bước cuối',2,1),
        ('d35_q_curve','H4',r'Dyna-Q 35\% $-$ Q-learning, cả đường cong',2,1),
        ('d15_q_curve','H4',r'Dyna-Q 15\% $-$ Q-learning, cả đường cong',2,1),
        ('d0_q_curve','H4',r'Dyna-Q 0\% $-$ Q-learning, cả đường cong',2,1)]
    pfmt=lambda p:'$<$0,0001' if p<1e-4 else vn(p,4)
    out['holm_table']=tabular(r'c>{\raggedright\arraybackslash}p{5.55cm}rrrr',
        [r'GT & Kiểm định & Ước lượng & CI 95\% & $p$ thô & $p$ Holm \\'],
        [f"{hyp} & {text} & {tn(S['holm'][k]['estimate']['mean']*scale,precision)} & {tci(S['holm'][k]['estimate'],precision,scale)} & "
         f"{pfmt(S['holm'][k]['p'])} & {pfmt(S['holm'][k]['p_holm'])} \\\\" for k,hyp,text,precision,scale in claims],colsep='3pt')
    C=S['cart_extra']
    out['holdout_filter_table']=tabular(r'>{\raggedright\arraybackslash}p{5.0cm}rr',[
        r'Đại lượng & Mọi bước & Bỏ bước kết thúc \\'],[
        f"Số trạng thái ($n$) & {grouped(S['holdout_states'])} & {grouped(C['holdout_kept_n'])} \\\\",
        f"Số bước đổi hành động & {grouped(S['holdout_flips'])} & {grouped(C['holdout_kept_flips'])} \\\\",
        f"Tỷ lệ đổi hành động gộp (\\%) & {tn(100*S['holdout_flips']/S['holdout_states'],3)} & {tn(C['holdout_kept_prev_pooled'],3)} \\\\",
        f"Hiệu quỹ đạo $-$ đều (điểm \\%) & {tcell(C['holdout_minus_box'],2)} & {tcell(C['holdout_kept_minus_box'],2)} \\\\",
        f"AUROC của $-m$ (tham chiếu) & {tcell(S['holdout_auroc']['true_margin'],3)} & {tcell(C['holdout_kept_auroc']['true_margin'],3)} \\\\",
        f"AUROC của $-\\widehat m$ (mô hình) & {tcell(C['holdout_model_auc'],3)} & {tcell(C['holdout_kept_auroc']['model_margin'],3)} \\\\",
        f"AUROC của $\\sigma_{{\\mathrm{{dyn}}}}$ & {tcell(S['holdout_auroc']['sigma_dyn'],3)} & {tcell(C['holdout_kept_auroc']['sigma_dyn'],3)} \\\\",
        f"AUROC của $S_{{\\mathrm m}}$ & {tcell(S['holdout_auroc']['unprivileged_score'],3)} & {tcell(C['holdout_kept_auroc']['unprivileged_score'],3)} \\\\",
        f"Hiệu $\\sigma_{{\\mathrm{{dyn}}}}-S_{{\\mathrm m}}$ & {tcell(C['holdout_sigma_minus_combined'],3)} & {tcell(C['holdout_kept_sigma_minus_sm'],3)} \\\\",
        f"Hiệu $(-m)-S_{{\\mathrm m}}$ & {tcell(S['holdout_auroc_gap'],3)} & {tcell(C['holdout_kept_gap'],3)} \\\\"],colsep='4pt')
    # The environment heads each group of four rows instead of taking a column.
    rows=[]
    for k,c in enumerate(M['cells']):
        if k%4==0:
            rows+=(['\\addlinespace'] if k else [])+[f"\\multicolumn{{8}}{{l}}{{\\textit{{{c['env_id']}}}}} \\\\"]
        rows.append(f"{c['seed']} & {c['step']//1000} & {grouped(round(c['eval_return']))} & {tcell(c['delta1'],3)} & "
                    f"{tcell(c['delta2'],3)} & {tcell(c['delta3'],3)} & {tn(c['rho_random'],3)} & {SIGNAL_TEX[c['best']]} \\\\")
    out['mujoco_table']=tabular('rrrrrrrc',[' & '.join(['Seed',stack('Bước','(k)'),stack('Tổng','thưởng'),
        stack(r'$\Delta_1$',r'[CI 95\%]'),stack(r'$\Delta_2$',r'[CI 95\%]'),stack(r'$\Delta_3$',r'[CI 95\%]'),
        stack(r'$\rho$(ngẫu','nhiên,','$y_A$)'),stack('Chỉ báo','tốt nhất','cho $y_A$')])+r' \\'],rows,colsep='2.5pt')
    # Returns and margin ranks are drawn in fig:lqr / fig:start; the tables keep only
    # what the figures do not show (supervisor feedback F58: one form per dataset).
    A=S['lqr']['lqr']
    head=' & '.join([r'$\beta$']+[grouped(k) for k in LQR_SCALES])+r' \\'
    full=' & '.join(['Quỹ đạo giữ đủ 500 bước (\\%)']+[tn(A[str(k)]['full']['mean']*100,1) for k in LQR_SCALES])+r' \\'
    flip=' & '.join(['Bước đổi hành động (\\%)']+[tn(A[str(k)]['flip_rate']['mean']*100,2) for k in LQR_SCALES])+r' \\'
    out['lqr_table']=tabular('l'+'r'*len(LQR_SCALES),[head],[full,flip],colsep='3pt')
    T=S['start'];rows=[]
    for degrees in TILT_DEGREES:
        L=T[str(degrees)]['levels']
        rows.append(f"{degrees}$^\\circ$ & {tn(L['0']['theta_error']['mean'],3)} & {tn(L['0']['margin']['mean'],3)} & "
                    f"{tn(L['1']['score_error']['mean'],4)} & {tn(L['10']['score_error']['mean'],3)} & {tn(L['10']['full']['mean']*100,1)} & {grouped(T[str(degrees)]['k95'])} \\\\")
    out['start_table']=tabular('rrrrrrr',[' & '.join([r'$\theta_0$',stack('Sai số góc',r'dự báo ($^\circ$)'),
        stack('Margin','trung vị'),stack('$e_Q$ trung vị',r'ở $\beta=1$'),stack('$e_Q$ trung vị',r'ở $\beta=10$'),
        stack('Giữ đủ 500 bước',r'ở $\beta=10$ (\%)'),r'$\beta_{95}$'])+r' \\'],rows,colsep='3pt')
    return out


def export(report):
    """Write the LaTeX macros and the tables into the report tree."""
    report=Path(report);(report/'generated').mkdir(parents=True,exist_ok=True)
    names={'cart_near':'CartNear','cart_far':'CartFar','cart_auc_margin':'CartAucMargin',
        'cart_auc_mse':'CartAucMse','cart_return_reference':'CartReturnRef',
        'cart_return_learned_model':'CartReturnModel','pair_loss_down':'PairLossDown',
        'pair_loss_up':'PairLossUp','pair_flip_down':'PairFlipDown','pair_flip_up':'PairFlipUp',
        'pair_loss_difference':'PairLossDiff','cart_return_difference':'CartReturnDiff',
        'cart_auc_difference':'CartAucDiff'}
    tex=[]
    for key,macro in names.items():
        d=SUMMARY[key];precision=6 if key.startswith('pair_loss') else 1 if key.startswith('cart_return') else 3
        scale=100 if key in ['cart_near','cart_far','pair_flip_down','pair_flip_up'] else 1
        if scale==100:precision=2
        tex.append('\\newcommand{\\'+macro+'}{'+vn(d['mean']*scale,precision)+'}')
        tex.append('\\newcommand{\\'+macro+'CI}{['+vn(d['low']*scale,precision)+'; '+vn(d['high']*scale,precision)+']}')
    # Counts the prose quotes directly, so the text can never drift from the run.
    for macro,value in [('NumSeeds',SUMMARY['seeds']),('GridRows',SUMMARY['grid_rows']),
                        ('PairRows',SUMMARY['pair_rows']),('CartRows',SUMMARY['cart_rows']),
                        ('CartFlips',SUMMARY['cart_flips_total']),
                        ('CartSeedsWithAuc',SUMMARY['cart_seeds_with_auc']),
                        ('ForkMdps',SUMMARY['fork_mdps']),('ForkPairs',SUMMARY['fork_pairs']),
                        ('ForkPositive',SUMMARY['fork_positive_mdps']),
                        ('ForkChanged',SUMMARY['fork_changed_pairs']),
                        ('MujocoCells',SUMMARY['mujoco_cells']),
                        ('MujocoNegative',SUMMARY['mujoco_delta2_negative']),
                        ('MujocoResolved',SUMMARY['mujoco_delta2_resolved']),
                        ('HoldoutStates',SUMMARY['holdout_states']),
                        ('HoldoutFlips',SUMMARY['holdout_flips']),
                        ('LawRows',SUMMARY['law_rows']),('LawStates',SUMMARY['law_states'])]:
        tex.append('\\newcommand{\\'+macro+'}{'+grouped(value)+'}')
    # Interval-valued additions from the three imported experiments.
    for macro,key,scale,precision in [
            ('ForkDiff','fork_difference',1,5),
            ('HoldoutPrev','holdout_prevalence',100,2),
            ('HoldoutPrivAuc',None,1,3),('HoldoutUnprivAuc',None,1,3),
            ('HoldoutSigmaAuc',None,1,3),('HoldoutGap','holdout_auroc_gap',1,3)]:
        source={'HoldoutPrivAuc':SUMMARY['holdout_auroc']['true_margin'],
                'HoldoutUnprivAuc':SUMMARY['holdout_auroc']['unprivileged_score'],
                'HoldoutSigmaAuc':SUMMARY['holdout_auroc']['sigma_dyn']}.get(macro) \
               or SUMMARY[key]
        tex.append('\\newcommand{\\'+macro+'}{'+vn(source['mean']*scale,precision)+'}')
        tex.append('\\newcommand{\\'+macro+'CI}{['+vn(source['low']*scale,precision)
                   +'; '+vn(source['high']*scale,precision)+']}')
    for macro,value,precision in [('LawCorr',SUMMARY['law_correlation'],3),
                                  ('LawResidual',SUMMARY['law_median_relative_residual']*100,1),
                                  ('LawResidualCorrected',SUMMARY['law_median_corrected_residual']*100,1),
                                  ('LawAgreement',SUMMARY['law_threshold_agreement']*100,1),
                                  ('LawAgreementNaive',SUMMARY['law_threshold_agreement_naive']*100,1),
                                  ('LawFlipAboveNaive',SUMMARY['law_flip_above_naive']*100,1),
                                  ('LawMarginCorr',SUMMARY['law_margin_correlation'],3),
                                  ('LawMarginCorrNaive',SUMMARY['law_margin_correlation_naive'],3),
                                  ('LawMarginResidual',SUMMARY['law_margin_residual']*100,2),
                                  ('LawMarginResidualNaive',SUMMARY['law_margin_residual_naive']*100,1),
                                  ('LawFlipBelow',SUMMARY['law_flip_below']*100,1),
                                  ('LawFlipAbove',SUMMARY['law_flip_above']*100,1)]:
        tex.append('\\newcommand{\\'+macro+'}{'+vn(value,precision)+'}')
    tex+=committee_macros()+lqr_macros()+start_macros()
    (report/'generated'/'numbers.tex').write_text('\n'.join(tex)+'\n')
    for name,text in tables().items():
        (report/'generated'/f'{name}.tex').write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report');args=p.parse_args();analyze(args.report)
