#!/usr/bin/env bash
# Storage-only compatibility adapter. No changes to frozen algorithms, budgets or evaluation.
set -euo pipefail
cd "$(dirname "$0")"
export RELEASE_CODE="$PWD"
exec bash "$PWD/../event_delta7/run.sh" - <<'PY'
import os,sys,json,numpy as np
sys.path.insert(0,os.environ["RELEASE_CODE"])
from unittest.mock import patch
from fcntl import flock,LOCK_EX,LOCK_NB
import protocol_release as p

def write_record(path,value):
    if path.parent==p.PANEL.parent and "records" in value:
        rows=[]
        for item in value["records"]:
            output={k:bool(v) if isinstance(v,np.bool_) else v for k,v in item.items()}
            assert output.keys()==item.keys() and all(output[k]==v for k,v in item.items())
            assert json.loads(json.dumps(output,allow_nan=False))==output
            rows.append(output)
        value=dict(value,records=rows)
    return original(path,value)

original=p.publish
assert p.FROZEN.is_file() and not p.SUMMARY.exists()
with (p.RUN/"register.lock").open("a+") as handle:
    flock(handle,LOCK_EX|LOCK_NB)
    p.lock()
    p.publish(p.RUN/"storage.json",dict(adapter=p.sha(p.CODE/"write_panel.sh"),configuration=p.sha(p.FROZEN),
           change="convert numpy.bool_ to an equal Python bool only in JSON trace records before serialization"))
    with patch.object(p,"publish",write_record):
        result=p.freeze()
    print("sealed",sum(len(z["ids"]) for z in result.values()))
PY
