"""Experiment runtime. Preserve shared numeric inputs and pin a single small controller."""

from pathlib import Path
import os
import subprocess
from search7 import common as library

REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LM = Path(os.environ.get("TIMECAP_QWEN9", library.CACHE / "Qwen3.5-9B" / REVISION))
DECODE = dict(library.DECODE, enable_thinking=False)
PHYSICAL_TO_LOGICAL = {0: 2, 1: 3, 2: 0, 3: 1}
assert PHYSICAL_TO_LOGICAL == library.PHYSICAL_TO_LOGICAL


def __getattr__(key):
    return getattr(library, key)


def check_weights():
    note = library.read(LM / "upstream.json")
    if not (note["id"] == "Qwen/Qwen3.5-9B" and note["sha"] == REVISION):
        raise ValueError("The experiment requires the registered 9B checkpoint")
    marks = library.read(LM / "checked.json")
    assert marks["revision"] == REVISION
    for name, e in marks["files"].items():
        fp = LM / name
        assert fp.stat().st_size == e["bytes"] and fp.stat().st_mtime_ns == e["modified"]
    return marks


def device(physical):
    """Only physical RTX 3090 cards 0 and 1 are valid, mapped to logical 2 and 3."""
    if physical not in (0, 1):
        raise ValueError("Only physical RTX 3090 cards 0 and 1 may be used")
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            str(physical),
        ],
        text=True,
    ).strip()
    name, space = line.split(",")
    if not name.endswith("RTX 3090") or int(space) < int(os.getenv("TIMECAP_FREE_MIB", "12288")):
        raise RuntimeError("Requested RTX 3090 unavailable: " + line)
    hw = library.device(physical)
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(PHYSICAL_TO_LOGICAL[physical])
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_name(0).endswith("RTX 3090"):
        raise RuntimeError("Visible hardware mismatch; declining to load model")
    return hw
