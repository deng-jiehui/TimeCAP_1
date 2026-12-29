"""Register the seven-task historical stress test before generating any later questions."""
from qualify import *
from check_free import REPS,BLOCKS
from requests9 import request_file
from release_index import pool,LEDGER,GROUPS,SECTIONS,signature
from release_vec import VECTORS
from PIL import __version__ as PILLOW
from fcntl import flock,LOCK_EX,LOCK_NB
from coefficients_late import coefficients_for

MAIN=PRIMARY+(("before","automatic"),("before","regular"),("before","agent"))
COMPARE=tuple(dict.fromkeys((*MAIN,*PAIRS,("before","automatic_pair"),("agent","agent_core"),
    ("agent","agent_balanced"),("automatic","automatic_balanced"),("before","credit"),
    ("before","auto"),("after","regular"))))
assert set(MAIN)<=set(COMPARE) and set(ARMS)>={k for p in COMPARE for k in p}


def provenance():
    meta=read(DONE)
    assert not meta["late_used"] and meta["scope"]==list(qualified()) and meta["n"]==94
    for f,s in meta["files"].items():assert sha(EVAL/f)==s
    for f,s in meta["source"].items():assert sha(CODE/(f+".py"))==s
    index=read(CATALOGUE)
    assert index["signature"]==signature()
    for g,s in index["groups"].items():assert s==sha(LEDGER/(g+".json"))
    assert index["sections"]==sha(SECTIONS) and index["coverage"]==sha(LEDGER/"coverage.csv")
    assert all(sha(HERE/name)==value for name,value in read(LOCK)["provenance"]["code"].items())
    assert read(SCREEN_RELEASE)["previous"]==previous()
    return dict(code={f.name:sha(f) for f in sorted(CODE.glob("*.py"))},old_lock=sha(LOCK),
      interpreter=sys.version.split()[0],launch=sha(CODE/"run.sh"),requirements=sha(CODE/"requirements.txt"),
      calibration=sha(DONE),base=sha(SCREEN_RELEASE),windows=sha(DATES),previous=previous(),
      catalog=sha(CATALOGUE),history={t:sha(PRACTICE/(t+".json")) for t in TASKS},
      requests={t:{p:sha(request_file(t,p)) for p in ("practice","cal")} for t in TASKS},
      stimuli={g:sha(VECTORS/(g+"_dev.json")) for g in ("state","practice","initial_events")},
      outcomes={t:{p:sha(MEASURED/p/(t+".json")) for p in ("practice","cal")} for t in TASKS})


def lock():
    provenance_now=provenance()
    if FROZEN.exists():
        assert read(FROZEN)["provenance"]==provenance_now
        return read(FROZEN)
    assert not PANEL.exists() and not SUMMARY.exists()
    for t in TASKS:
        off,slope=coefficients_for(t)
        z=state(t)
        np.testing.assert_array_equal((off+slope*z["p"][:,late(t)]).argmax(-1),z["pred"][:,late(t)])
    cfg=dict(provenance=provenance_now,arms=ARMS,seed=SEED,seeds=SEEDS,n=LATER,budget=1,temperature=0.,
           max_new_tokens=48,top_p=1.,paired=COMPARE,primary=MAIN,blocks=BLOCKS,repetitions=REPS,
           strength=STRENGTH,maximum_odds=np.exp(LOSS_CAP),selected=read(DONE)["automatic"],
           selection="Choose a non-generative reference by equal F1 and AUROC on the two previously qualified "
           "early calibration tasks. One read per origin if available, same scoring rule and measurements.",
           method="Estimate probability-loss gain for asking before access. Require an additional historical "
           "source-pair advantage before replacing the automatic read in the two-step arm. Pre-only and "
           "post-only controls. No preset list for generated searches. All alternative queries are replayed "
           "offline, so the effective number of queries is not an actual wall-time measurement.",
           notes="Later interval of 375 is the calibration of an older study, never an independent validation. "
           "Fit prefixes end before the 231-point intermediate review. That entire block and the previous 382 "
           "are excluded from interventions and labels. No accesses to the original endpoint truths.",
           target_answers=False,utc=utc())
    publish(FROZEN,cfg)
    return cfg


def verify_bank():
    ctx=lock()
    info=read(PANEL)
    assert info["config"]==sha(FROZEN) and not info["target_answers"] and info["n"]==LATER
    out={}
    for t in TASKS:
        f=PANEL.parent/(t+".npz")
        assert info["files"][t]==sha(f) and info["queries"][t]==sha(request_file(t,"later"))
        assert info["decisions"][t]==sha(f.with_suffix(".json"))
        assert info["responses"][t]==sha(MEASURED/"later"/(t+".json"))
        with np.load(f,allow_pickle=False) as h:z=dict(h)
        assert list(z["arms"])==list(ARMS) and list(z["seeds"])==list(SEEDS)
        n=len(late(t))
        assert z["p"].shape==(len(ARMS),3,n,len(SPEC[t]["classes"]))
        for k in ("ids","dates","times"):np.testing.assert_array_equal(z[k],clock(t)[k])
        assert (z["p"]>0).all() and np.isfinite(z["p"]).all()
        np.testing.assert_array_equal(z["p"][ARMS.index("regular")],state(t)["p"][:,late(t)])
        np.testing.assert_array_equal(z["p"][ARMS.index("automatic")],z["p"][ARMS.index(ctx["selected"])])
        out[t]=z
    assert sum(len(z["ids"]) for z in out.values())==LATER
    return out


def freeze():
    assert FROZEN.exists()
    config=lock()
    if PANEL.exists():return verify_bank()
    started=monotonic()
    assert not SUMMARY.exists()
    activate()
    pool()
    files,actions,decisions,outputs={},{},{},{}
    for tag in ("later_events","later"):
        from encode_changes import texts
        from embed import vector_table,code
        import hashlib
        report=read(VECTORS/(tag+"_dev.json"))
        checksum=hashlib.sha256()
        keys=dict.fromkeys(code(s) for s in texts(tag,"dev"))
        assert digest(list(keys))==report["spec"]["ids"]
        for key in keys:checksum.update(vector_table()[key].tobytes())
        assert report["hash"]==checksum.hexdigest()
    for t in TASKS:
        records=verify_queries(t,"later")
        assert len(records)==len(late(t))
        actions[t]=sha(request_file(t,"later"))
        outputs[t]=sha(MEASURED/"later"/(t+".json"))
        f=PANEL.parent/(t+".npz")
        note=f.with_suffix(".json")
        if not note.exists():
            before=monotonic()
            data,trace=predictions(t,"later",config["selected"])
            sig=save_npz(f,**data)
            publish(note,dict(file=sig,config=sha(FROZEN),actions=actions[t],records=trace,
                        seconds=monotonic()-before,utc=utc()))
        saved=read(note)
        assert saved["file"]==sha(f) and saved["config"]==sha(FROZEN) and saved["actions"]==actions[t]
        files[t],decisions[t]=sha(f),sha(note)
        print(utc(),t,len(records),"frozen",flush=True)
    publish(PANEL,dict(files=files,queries=actions,decisions=decisions,responses=outputs,
       config=sha(FROZEN),n=LATER,target_answers=False,utc=utc(),seconds=monotonic()-started))
    return verify_bank()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=("register","freeze","verify"))
    args=cli.parse_args()
    with (RUN/"register.lock").open("a+") as h:
        flock(h,LOCK_EX|LOCK_NB)
        if args.stage=="register":print(lock()["selected"])
        elif args.stage=="freeze":print(len(freeze()))
        else:print("verified",sum(len(q["ids"]) for q in verify_bank().values()))
