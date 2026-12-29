"""Use matched pair directions and one common target per forecast origin. Do not tune on the second segment."""
from shared_judge import *

LEARNED=NEUTRAL/"weights.json"
SENT=NEUTRAL/"generation.json"
CHECKPOINT_ROOT=NEUTRAL/"models"


def reverse_(pairs,ids,indices):
    assert len(pairs)==len(ids)and set(indices)<=set(ids)
    idx=set(indices)
    return [p[::-1]if j in idx else p for p,j in zip(pairs,ids,strict=True)]


def binding_shared(phase):
    assert phase==A
    return dict(credits=sha(NEW_SIDES),template=sha(WEIGHTSET),source=sha(Path(__file__)),
                plan=sha(STUDY),fixed=sha(CHRON))


@lru_cache(maxsize=1)
def layout_():
    clocked.verify_dated()
    moves=rewards()["exchange"]
    base,jobs,ext=clocked.credit_sets()
    plans={};origins={}
    for h,slots in material_()["sets"].items():
        ids=slots[RAW]
        initial=base[RAW,h]
        known={digest(initial["pairs"]):RAW}
        for g in ARMS_NEW:
            flip=moves[h][g]
            arr=reverse_(initial["pairs"],ids,flip)
            assert reverse_(arr,ids,flip)==initial["pairs"]
            assert sum(a!=b for a,b in zip(arr,initial["pairs"],strict=True))==len(flip)
            fingerprint=digest(arr)
            origins[g,h]=known.setdefault(fingerprint,g)
            if origins[g,h]==g:plans[g,h]=dict(initial,pairs=arr)
    assert len({digest(z["pairs"])for z in plans.values()})==len(plans)
    return (plans,jobs,ext),origins


def model_shared(g,h,b):
    assert g in ARMS_NEW and b in SEEDS
    return CHECKPOINT_ROOT/f"{g}_{h}_r{RANK}_lr2e4_b{BATCH}_s{b}.pt"


@contextmanager
def train_environment():
    # Shared fitter, once per distinct ordered sequence. Neither phase uses a later adapter.
    pack,_=layout_()
    original_check=clocked.verify_dated.__wrapped__
    with patch.multiple(clocked,credit_sets=lambda:pack,WEIGHTSET=LEARNED,MODELS_=CHECKPOINT_ROOT,
          CALRUN=NEUTRAL,verify_dated=original_check,date_ckpt=model_shared,sequence_key=binding_shared):
        yield


@lru_cache(maxsize=1)
def trained_():
    assert LEARNED.exists()
    with train_environment():
        return clocked.verify_dated()


def learn_(physical):
    if LEARNED.exists():return trained_()
    if not layout_()[0][0]:
        publish(LEARNED,dict(binding=binding_shared(A),metadata={},utc=utc(),device=None,seconds=0.))
    else:
        # ustc verified physical RTX 3090 0/1 only, remapped to 2/3 by the shared launcher and checked before load.
        with train_environment():clocked.fit_dated(physical)
    return trained_()


def segment_file(g,b,h):
    if g==RAW:return clocked.generated_at(g,b,h)
    return NEUTRAL/f"{new_tag(g,b)}_{h}.json"


def author_(g,physical=None,verify=False):
    trained_()
    assert g in ARMS_NEW and MADE.exists()
    _,sources=layout_()
    log_file=NEUTRAL/(g+"_leads.json")
    if verify:assert log_file.exists()
    t0=monotonic()
    rows=[];links={}
    model=None
    try:
        for h,subset in clocked.batches():
            source=sources[g,h]
            for b in SEEDS:
                note=segment_file(source,b,h)
                if not note.exists():
                    assert source==g and not log_file.exists()
                    if model is None:
                        hardware(physical)  # ustc physical RTX 3090 0/1 via logical CUDA 2/3 only.
                        model=Model(NEUTRAL/(g+".sqlite"),physical)
                        model.model.requires_grad_(False)
                checkpoint_path=clocked.date_ckpt(source,h,b)if source==RAW else model_shared(source,h,b)
                with patch.object(clocked,"WEIGHTSET",WEIGHTSET if source==RAW else LEARNED):
                    found=clocked.subset_query(model,checkpoint_path,h,new_tag(source,b),subset,note)
                links[note.name]=sha(note)
                rows.extend(dict(r,tag=new_tag(g,b))for r in found)
    finally:
        if model:model.close()
    assert len(rows)==len({(x["tag"],x["id"])for x in rows})==107*len(SEEDS)
    spec=dict(fitting=sha(LEARNED),reference=sha(MADE),sources=links,rows=digest(rows))
    if not log_file.exists():
        publish(log_file,dict(spec=spec,utc=utc(),device=model.device if model else None,seconds=monotonic()-t0))
    assert read(log_file)["spec"]==spec
    return rows


@lru_cache(maxsize=1)
def written_():
    rows=[v for g in ARMS_NEW for v in author_(g,verify=True)]
    spec=dict(models=sha(LEARNED),logs={g:sha(NEUTRAL/(g+"_leads.json"))for g in ARMS_NEW},payload=digest(rows))
    if not SENT.exists():publish(SENT,dict(spec=spec,utc=utc()))
    assert read(SENT)["spec"]==spec
    return rows


def check_reverse():
    p=[["a","b"],["x","y"],["u","v"]]
    out=reverse_(p,[1,4,5],[1,5])
    assert out==[["b","a"],["x","y"],["v","u"]]
    assert reverse_(out,[1,4,5],[1,5])==p
    assert reverse_(p,[1,4,5],[])==p
    return len(p)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cmd",choices=("test","preflight","fit","check",*ARMS_NEW,"verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    args=p.parse_args()
    with locked_task("fit_"+(args.cmd if args.cmd in ARMS_NEW else "control")):
        if args.cmd=="test":print(check_reverse())
        elif args.cmd=="preflight":print(len(layout_()[0][0]),Counter(layout_()[1].values()))
        elif args.cmd=="fit":print(len(learn_(args.physical)["metadata"]))
        elif args.cmd=="check":print(len(trained_()["metadata"]))
        elif args.cmd=="verify":print(Counter(x["status"]for x in written_()))
        else:print(Counter(x["status"]for x in author_(args.cmd,args.physical)))
