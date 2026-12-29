"""Accept precisely the JSON representation of a tuple of three seeds. No work on a GPU."""
from pathlib import Path
import runpy, sys, json
from unittest.mock import patch

here=Path(__file__).resolve()
base=here.parents[1]
sys.path.insert(0,str(base))
import change_model as source

original=source.bind


def serialized():
    spec=original()
    assert spec["training_seeds"]==(2022,2024,2026)
    return dict(spec,training_seeds=list(spec["training_seeds"]))


def restore():
    calls=source.read(source.QUEST)["spec"]
    saved=source.read(source.COMPLETE_READ)
    original_spec=original()
    assert json.loads(json.dumps(original_spec))==calls["version"]==serialized()
    assert source.digest(original_spec)==source.digest(serialized())
    assert saved["identity"]==source.sha(source.QUEST)
    assert len(calls["new"])==saved["counts"][0]==len(saved["values"])
    assert set(calls["new"])==set(saved["values"])
    assert not set(calls["old"])&set(calls["new"])
    receipt=source.DEST/"conditional/serialized.json"
    evidence=dict(code=source.sha(here),legacy=source.sha(source.DIR/"change_model.py"),
          outputs=source.sha(source.COMPLETE_READ),calls=source.sha(source.QUEST),signature=source.sha(source.PACKAGE),
          updates=["training_seeds tuple serialized to JSON list"])
    if not receipt.exists():
        assert not source.PREDICTION.exists() and not source.FINISHED.exists()
        source.publish(receipt,evidence)
    assert source.read(receipt)==evidence
    with patch.object(source,"bind",serialized):
        if sys.argv[1:]==["read"]:
            print("verified experiment origins",len(source.response_data()))
            return
        assert len(sys.argv)==2 and sys.argv[1] in ("freeze","simulate","assess","verify")
        runpy.run_path(str(base/"change_scores.py"),run_name="__main__")


if __name__=="__main__":restore()
