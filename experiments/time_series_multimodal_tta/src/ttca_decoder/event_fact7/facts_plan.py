"""Register the comparisons without target feedback. This protocol exposes no test/review stage."""
from evidence_response import *
from clock_vectors import ready,MARK
from screen import validate as screening,SKILL,SCOPE
from check_claims import verify_output,manifest
from claim_extras import collect,FINAL,JOBS
from check_free import REPS,BLOCKS
from proof_tests import exercise
from fcntl import flock,LOCK_EX,LOCK_NB

MAIN=(("agent","regular"),("agent","auto"),("agent","strong"),("agent","paired"),
      ("agent","same_strong"),("agent","free"),("clock","strong"),("adaptive","machine"))
OTHER=(("clock","regular"),("clock","auto"),("clock","free"),("clock","ground"),
       ("ground","free"),("ground","auto"),("ground","strong"),("ground","regular"),
       ("free","regular"),("free","auto"),("free","strong"),("auto","regular"),("strong","regular"),
       ("paired","regular"),("merged","regular"),("agent","merged"),("agent","agent_title"),
       ("agent","agent_blank"),("agent","same_auto"),("agent","same_paired"),("agent","same_free"),
       ("agent","clock"),("agent","valid"),("agent","verified"),("agent","aligned_ground"),
       ("agent","time_proof"),("valid","clock"),("valid_ground","ground"),("time_proof","clock"),
       ("ground_proof","ground"),("free_proof","free"),("agent","free_proof"),
       ("ground_proof","free_proof"),("time_proof","ground_proof"),("agent","agent_core"),
       ("clock","clock_core"),("free","front"),("auto","ordinary_core"),("ground","ground_core"),
       ("strong","original"),("clock","clock_title"),("strong","strong_title"),
       ("adaptive","regular"),("adaptive","agent"),("adaptive","strong"),("machine","strong"),
       ("with_agent","machine"),("with_agent","strong"),("with_agent","regular"),
       ("agent_balanced","regular_balanced"),("agent_balanced","strong_balanced"),
       ("agent_balanced","auto_balanced"),("adaptive_balanced","machine_balanced"),
       ("clock_balanced","strong_balanced"))
COMPARE=MAIN+OTHER
assert len(set(COMPARE))==len(COMPARE)
assert set(ARMS)=={item for pair in COMPARE for item in pair}
PLAN_SPECS=FACTS/"design.json"
GUARD=FACTS/"plan.lock"


def base_signature():
    screening()
    assert read(PREFLIGHT)["code"]==sha(CODE_DIR/"proof_tests.py")
    return dict(archive=sha(MANUAL),screen=sha(SKILL),test=sha(PREFLIGHT),
                previous=sealed_versions(),versions={f.name:sha(f) for f in sorted(CODE_DIR.glob("*.py"))},
                runner=sha(CODE_DIR/"run.sh"),requirements=sha(CODE_DIR/"requirements.txt"))


def design():
    policy=dict(version=base_signature(),split=SIZES,params=dict(seed=SEED,training_seeds=SEEDS,
       model="Qwen3.5-9B",temperature=0.,top_p=1.,max_new_tokens=48,maximum_documents=1,
       scoring="same one-token conditional classifier for every reader; cached readings shared by all policies",
       max_read_characters=LIMIT_DISPLAY,maximum_odds_ratio=float(np.exp(LOSS_CAP)),strength=STRENGTH,
       resamples=REPS,blocks=BLOCKS),scope=SCOPE,arms=ARMS,main=MAIN,comparisons=COMPARE,
       training="Only 272 resolved practice positions. Compare mean Brier reductions to abstention for adaptive routes.",
       intervention="A first free query and a second open rewrite from catalogue metadata. Check forecast-valid "
                    "overlap for explicit revision requests, reject conflicting time references, and require the "
                    "actual returned passage to support the request. Reject means exact unmodified probabilities. "
                    "The same clocked request is also given to the automatic route in the shared-goal controls.",
       basis="Common change in class logits from a single reported fact relative to the same prompt without it. "
             "Subtracting the two predictions holds the reader, baseline and history fixed.",
       caution="Exploratory old calibration only. No held validation. Only the two previously qualified tasks "
               "may inform development. All seven are reported. No response-based tuning on any review dates.",
       old_review_truth=False,endpoint_truth=False)
    if not PLAN_SPECS.exists():
        assert not MANIFEST.exists() and not FORECAST.exists() and not COMPLETE.exists()
        publish(PLAN_SPECS,dict(policy=policy,utc=utc()))
    assert digest(read(PLAN_SPECS)["policy"])==digest(policy)
    return sha(PLAN_SPECS)


def bind():
    fingerprint=design()
    vec=ready()
    verify_output("early")
    collect()
    entry=dict(design=fingerprint,vector=vec,requests=sha(SUMMARY_QUERY),rewrites=sha(MARK),
                checks=sha(FINAL),mapping=sha(JOBS),primary=sha(manifest("early")),old_review_truth=False,
                answers_loaded_for_current_scoring=False)
    if not MANIFEST.exists():
        assert not FORECAST.exists() and not COMPLETE.exists()
        publish(MANIFEST,dict(items=entry,utc=utc()))
    assert read(MANIFEST)["items"]==entry
    return sha(MANIFEST)


def verify():
    manifest=read(FORECAST)
    assert manifest["bound"]==bind() and manifest["n"]==SIZES["cal"]
    data={}
    for t in TASKS:
        f=FORECAST.parent/(t+".npz")
        assert sha(f)==manifest["files"][t] and sha(PRACTICE/(t+".json"))==manifest["training"][t]
        with np.load(f,allow_pickle=False) as z:arr=dict(z)
        v=view(t)
        sub=points(t,"cal")
        assert arr["arms"].tolist()==list(ARMS) and arr["seeds"].tolist()==list(SEEDS)
        for key in ("times","dates","ids"):np.testing.assert_array_equal(arr[key],v[key][sub])
        b=arr["p"]
        assert b.shape==(len(ARMS),len(SEEDS),len(sub),len(SPEC[t]["classes"]))
        assert (b>0).all() and np.isfinite(b).all()
        np.testing.assert_array_equal(b[0],v["p"][:,sub])
        np.testing.assert_array_equal(b[ARMS.index("agent_blank")],b[0])
        np.testing.assert_array_equal(arr["pred"][ARMS.index("regular_balanced")],v["pred"][:,sub])
        data[t]=arr
    assert sum(len(x["ids"]) for x in data.values())==SIZES["cal"]
    return data


def freeze():
    if FORECAST.exists():return verify()
    assert not COMPLETE.exists()
    h=bind()
    start=monotonic()
    outputs={}
    gains={}
    for t in TASKS:
        train(t)
        gains[t]=sha(PRACTICE/(t+".json"))
        z=predictions(t)
        outputs[t]=save_npz(FORECAST.parent/(t+".npz"),**z)
        print(utc(),"frozen",t,len(z["ids"]),flush=True)
    publish(FORECAST,dict(bound=h,files=outputs,training=gains,n=SIZES["cal"],utc=utc(),
           seconds=monotonic()-start,scope="existing calibration forecasts",held_labels=False,
           old_review_truth=False,endpoint_truth=False))
    return verify()


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("action",choices=("design","freeze","verify"))
    a=parser.parse_args()
    with GUARD.open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if a.action=="design":print(design())
        else:print("complete",len((freeze if a.action=="freeze" else verify)()))
