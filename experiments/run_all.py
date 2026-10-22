"""Run the fixed thesis protocol and record source/data hashes.

    python experiments/run_all.py                          # full protocol, writes results/
    python experiments/run_all.py --out /tmp/wm --seeds 3  # quick run in another folder, nothing here overwritten
    python experiments/run_all.py --only 3                 # rerun experiment 3 in place, record a partial run
    python experiments/run_all.py --refresh-manifest       # rehash sources only, no experiment

The refresh mode is for edits that cannot change a result: comments, documents,
analysis scripts, tests. It refuses to run if a result CSV or a frozen file no
longer matches the manifest, and it keeps the source hashes of the actual run.
"""
import sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
import argparse,hashlib,json,time,platform
from datetime import datetime, timezone
import numpy,scipy,torch,gymnasium
from experiments import common
from experiments import (exp1_gridworld_margins,exp2_cartpole_continuous,
    exp3_baseline_comparison,exp4_fork_signed_direction,exp5_mujoco_signal_audit,
    exp6_cartpole_holdout,exp7_first_order_law,exp8_cartpole_lqr,exp9_cartpole_start)

EXPERIMENTS=[exp1_gridworld_margins,exp2_cartpole_continuous,exp3_baseline_comparison,
             exp4_fork_signed_direction,exp5_mujoco_signal_audit,exp6_cartpole_holdout,exp7_first_order_law,
             exp8_cartpole_lqr,exp9_cartpole_start]
# The MuJoCo per-state tables come from the GPU stage and are inputs here, not
# outputs; hash them so a silent edit cannot pass verification.
FROZEN_DIRS=['mujoco_signal_audit']


def hashes(paths,base=REPO):
    return {str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file() and not p.name.startswith('.')}


def source_files():
    """The code that produces the result CSVs."""
    return list((REPO/'src').rglob('*.py'))+list((REPO/'experiments').glob('*.py'))


def provenance():
    """Hashes of everything that is not produced by the CPU protocol itself."""
    return dict(analysis_sha256=hashes(list((REPO/'scripts').glob('*.py'))+list((REPO/'tests').glob('*.py'))),
                frozen_evidence_sha256=hashes([p for d in FROZEN_DIRS for p in (REPO/'results'/d).rglob('*')]))


def run(out=None,seeds=None):
    if out:
        common.ROOT=Path(out).resolve();(common.ROOT/'results').mkdir(parents=True,exist_ok=True)
    if seeds:
        common.SEEDS[:]=common.SEEDS[:seeds]  # in place: every experiment imported this list
    start=time.time();source=hashes(source_files())
    for exp in EXPERIMENTS:exp.run()
    manifest=dict(protocol='thesis-v3' if not (out or seeds) else 'thesis-v3 (partial check)',
        utc=datetime.now(timezone.utc).isoformat(),seeds=common.SEEDS,
        seconds=time.time()-start,python=platform.python_version(),platform=platform.platform(),
        versions={m.__name__:m.__version__ for m in [numpy,scipy,torch,gymnasium]},
        source_sha256=source,result_sha256=hashes((common.ROOT/'results').glob('*.csv'),common.ROOT),
        **provenance())
    (common.ROOT/'results'/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def rerun(number):
    """Rerun one experiment in place. Every other CSV must still match the manifest,
    and the manifest records that this file comes from a later partial run."""
    exp=next(e for e in EXPERIMENTS if e.__name__.split('.')[-1].startswith(f'exp{number}_'))
    path=REPO/'results'/'manifest.json';manifest=json.loads(path.read_text())
    csvs=lambda:hashes((REPO/'results').glob('*.csv'))
    before=csvs()
    if before!=manifest['result_sha256']:
        raise SystemExit('A result CSV differs from the manifest: run the full protocol instead.')
    start=time.time();source=hashes(source_files());exp.run();after=csvs()
    changed=sorted(k for k in after if after[k]!=before.get(k))
    others=[k for k in changed if not Path(k).name.startswith(f'exp{number}_')]
    if others:
        raise SystemExit(f'Experiment {number} also changed {others}: run the full protocol instead.')
    manifest.setdefault('source_sha256_at_run',manifest['source_sha256'])
    manifest.setdefault('partial_runs',[]).append(dict(experiment=exp.__name__,files=changed,
        utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-start,platform=platform.platform(),
        previous_sha256={k:before.get(k) for k in changed}))
    manifest.update(source_sha256=source,result_sha256=after,**provenance())
    path.write_text(json.dumps(manifest,indent=2)+'\n')


def refresh():
    path=REPO/'results'/'manifest.json';manifest=json.loads(path.read_text())
    if hashes((REPO/'results').glob('*.csv'))!=manifest['result_sha256']:
        raise SystemExit('A result CSV differs from the manifest: rerun the protocol instead.')
    current=provenance()
    changed=[k for k,v in manifest['frozen_evidence_sha256'].items() if current['frozen_evidence_sha256'].get(k)!=v]
    if changed:
        raise SystemExit(f'Frozen evidence changed: {changed}')
    source=hashes(source_files())
    if source!=manifest['source_sha256']:
        manifest.setdefault('source_sha256_at_run',manifest['source_sha256'])
        manifest['source_sha256']=source
    manifest.update(current)
    manifest['refreshed_utc']=datetime.now(timezone.utc).isoformat()
    manifest['refresh_note']=('Hashes refreshed without rerunning any experiment. Result CSVs and frozen '
        'evidence matched the manifest; source_sha256_at_run keeps the hashes of the code that produced them.')
    path.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out',help='write results/ under this directory instead of the repository')
    parser.add_argument('--seeds',type=int,help='use only the first N seeds of the fixed grid')
    parser.add_argument('--only',type=int,choices=range(1,10),help='rerun one experiment in place')
    parser.add_argument('--refresh-manifest',action='store_true',help='rehash sources, run nothing')
    args=parser.parse_args()
    if args.refresh_manifest:
        refresh()
    elif args.only:
        rerun(args.only)
    else:
        if args.seeds and not args.out:
            parser.error('--seeds without --out would overwrite the committed results')
        run(args.out,args.seeds)
