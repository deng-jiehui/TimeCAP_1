"""Predeclare attribution, chronological availability, and a prediction-based reward before retrieval."""
from replay_data import (OUT, SETUP, PARTS, TASKS, SPEC, SEEDS, SEED, REVISION, SYSTEM, LIMIT, HERE, FROZEN,
                         data, check, read, digest, publish, sha, utc, ready, np, monotonic, ArgumentParser)
from replay_archive import MANIFEST
from replay_writer import INIT,ALT
import itertools

PLAN=OUT/'design.json'
AUTOMATIC='history'
TARGET='target'
MAIN='learned'
SHUFFLE='shuffled'
BASE='background'
POLICIES=(AUTOMATIC,TARGET,INIT,ALT,MAIN,SHUFFLE)
GRID=(0.,1/16,1/8,1/4,1/2,1.)
ARMS=(BASE,*POLICIES,'agent_title','auto_title','auto_equal','agent_calibrated','auto_calibrated',
      'target_calibrated','other','agent_fallback','agent_fixed','auto_fixed')
PAIRS=((MAIN,BASE),(MAIN,AUTOMATIC),(MAIN,TARGET),(MAIN,INIT),(MAIN,SHUFFLE),(MAIN,'agent_title'))
SECONDARY=((MAIN,ALT),(MAIN,'other'),(MAIN,'auto_equal'),(MAIN,'agent_fallback'),
           ('agent_calibrated','auto_calibrated'),('agent_calibrated','target_calibrated'),
           ('agent_fixed','auto_fixed'),('agent_fixed',BASE),('agent_calibrated',BASE),
           ('auto_calibrated',BASE),(AUTOMATIC,'auto_title'),(AUTOMATIC,BASE),(TARGET,BASE),(INIT,BASE))
BLOCKS=(8,4,16)
B=20000


def ends(t,part):
    return int(max(data(t,part)['end']))+1


def earlier(t,part,subpart='fit'):
    """Use complete past blocks only. One shared checkpoint per available history, not per domain."""
    assert part in PARTS and subpart in PARTS and PARTS.index(subpart)<PARTS.index(part)
    start=int(data(t,part)['times'][0])
    return tuple(x for x in check()['qualify'] if ends(x,subpart)<start)


def schedule():
    return {s:{t:list(earlier(t,s)) for t in TASKS}for s in PARTS[1:]}


def key(history):
    return digest(list(history))[:12]


def histories():
    return {key(v):v for rows in schedule().values() for v in rows.values()}


def design():
    assert not FROZEN.exists()
    early=check()
    spec=dict(baseline=sha(SETUP),archive=sha(MANIFEST),preflight=early['screen'],eligible=early['qualify'],
       proposal=sha(HERE/'replay_writer.py'),index=sha(HERE/'replay_index.py'),code=sha(HERE/'replay_plan.py'),
       report='Repeated development in original training dates only. Never select on historical replay.',
       generation=dict(revision=REVISION,temperature=0,top_p=1,seed=SEED,token_limit=LIMIT,system=digest(SYSTEM)),
       seeds=list(SEEDS),calibration=list(GRID),blocks=list(BLOCKS),replicates=B,
       checkpoint_schedule=schedule(),calibration_schedule={t:list(earlier(t,'replay','calibrate'))for t in TASKS},
       arms=list(ARMS),primary=list(map(list,PAIRS)),secondary=list(map(list,SECONDARY)),
       questions='Propose two independent open-ended leads sequentially, before any retrieval. Second sees first '
         'wording only. On deployment choose ONE request before looking up either outcome. No fixed source list. '
         'A STOP from the first question is respected; use a valid second only for malformed first. '
         'After assignment, read the union for counterfactual controls. Never return their hits to the selector.',
       training='Train only within the first block on matched distinct hits, using the signed marginal decrease '
         'of Brier loss at the routine forecast averaged over its seeds. Same body and zero reward difference are '
         'ties. Pairwise log-likelihood preference update of last MLP LoRA (r8, alpha16, lr=.0002, batch 2, '
         'epochs 3, beta 2, small preferred-answer likelihood regularizer .1). Shuffle signs within task for null. '
         'Use the likelihood change relative to the frozen writer, normalized by tokens, to select a proposed '
         'question. The writer and all its checkpoints receive no result or news text for that date.',
       controls='Fixed routine prior, automatic question with history, question alone, first and second new questions, '
         'shuffled feedback, other admissible question, exact selected heading, common coverage and mandatory-lookup controls versus automatic, '
         'independent strength for strong automatic controls, automatic fallback for a skipped query and fixed nonzero weight. '
         'Each route uses the same reader, article pool, one lookup limit, article and passage scoring. '
         'Generating two proposals and comparing them incurs extra compute. Alternative reads are offline only.',
       reader='Frozen 9B reads one dated passage independent of generator, forecast probabilities and query. '
         'Semantic options are the same forecast classes plus abstention. q_j is unconditional evidence mass. '
         'p_new=p+alpha*(q-p*sum(q)); abstention returns exactly to p. No updates for missing input. '
         'Hold prior decision history fixed per timestamp in all arms for exact isolation. '
         'Grid by calibration macro-F1 then AUROC on eligible completed tasks only, smaller alpha on a tie. '
         'Primary common weight uses equal votes of the learned and both automatic policies. '
         'A second comparison gives each its own weight. Fixed strength diagnostic uses 1/4. '
         'Eligibility from early skill only. Report former eligible subset separately.',
       analysis='All assigned origins, three matched training seeds. Time-block bootstrap within calendar, shared '
          'draws across all tasks with that calendar, including sensitivity to 4 and 16 observations. '
          'Pointwise and familywise quantiles. McNemar exact on majority vote and matched origin differences. '
          'No fresh-test or superiority claim. Verify assignment freeze before retrieving, prediction freeze before scoring.')
    if not ready(PLAN,spec):
        publish(PLAN,dict(spec=spec,utc=utc()))
    print('eligible',early['qualify'],'histories',histories(),flush=True)
    print('prior calibrated blocks',spec['calibration_schedule'],flush=True)


def contract():
    spec=read(PLAN)['spec']
    assert spec['code']==sha(HERE/'replay_plan.py')
    assert spec['archive']==sha(MANIFEST) and spec['baseline']==sha(SETUP)
    assert spec['proposal']==sha(HERE/'replay_writer.py') and spec['index']==sha(HERE/'replay_index.py')
    return spec


if __name__=='__main__':
    ArgumentParser().parse_args()
    design()
