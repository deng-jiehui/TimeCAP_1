"""CPU-only checks of the finite replay launcher's handoff using a fake driver and runner."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
SMI = r"""#!/bin/bash
set -eu
[[ "$1" == "-i" ]]
if [[ "$3" == --query-compute-apps=* ]]; then
    [[ -z "${OWNER:-}" ]] || echo "$OWNER"
    exit 0
fi
[[ "$3" == "--query-gpu=index,name,memory.free,utilization.gpu" ]]
echo "$2" >> "$TRACE"
if [[ -n "${TRANSIENT:-}" ]] && [[ ! -e "$TRACE.recheck" ]]; then
    touch "$TRACE.recheck"
    echo "$2, NVIDIA GeForce RTX 3090, 24251, 96"
else
    echo "${SAMPLE:-$2, NVIDIA GeForce RTX 3090, 24251, 0}"
fi
"""


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / 'samples'
        for name, content in [('nvidia-smi', SMI), ('sleep', '#!/bin/bash\nexit 0\n')]:
            path = self.root / name
            path.write_text(content)
            path.chmod(0o700)
        self.env = dict(PATH=str(self.root) + ':' + os.defpath, TRACE=str(self.trace),
                        CUDA_VISIBLE_DEVICES='')

    def check(self, physical='0', logical='2', **env):
        return subprocess.run(['bash', HERE / 'ready_gpu.sh', physical, logical],
                              env={**self.env, **env}, text=True, capture_output=True, timeout=10)

    def test_mapping(self):
        self.assertEqual(self.check('0', '3').returncode, 2)
        self.assertEqual(self.check('2', '0').returncode, 2)
        self.assertFalse(self.trace.exists())
        self.assertEqual(self.check('1', '3').returncode, 0)
        self.assertEqual(self.trace.read_text(), '1\n')

    def test_real_owner_has_priority(self):
        self.assertEqual(self.check(OWNER='9645').returncode, 1)
        self.assertEqual(self.trace.read_text(), '0\n')

    def test_idle_recheck(self):
        self.assertEqual(self.check(TRANSIENT='yes').returncode, 0)
        self.assertEqual(self.trace.read_text(), '0\n0\n')

    def test_do_not_relax_thresholds(self):
        for free, pct in ((21999, 0), (24251, 6)):
            sample = f'0, NVIDIA GeForce RTX 3090, {free}, {pct}'
            self.assertEqual(self.check(SAMPLE=sample).returncode, 1)
        self.assertEqual(len(self.trace.read_text().splitlines()), 24)

    def test_bad_telemetry(self):
        for sample in ('0, NVIDIA GeForce RTX 4090, 24251, 0', '1, NVIDIA GeForce RTX 3090, 24251, 0',
                       '0, NVIDIA GeForce RTX 3090, 24251, N/A', 'unknown',
                       '0, NVIDIA GeForce RTX 3090, 24251, 0\n0, NVIDIA GeForce RTX 3090, 24251, 0'):
            with self.subTest(sample=sample):
                self.assertEqual(self.check(SAMPLE=sample).returncode, 2)

    def test_cached_steps(self):
        # Mirror just enough of the directory tree to exercise the real stage logic in isolation.
        app = self.root / 'src/ttca_decoder/event_replay7'
        app.mkdir(parents=True)
        for name in ('stage.sh', 'ready_gpu.sh'):
            shutil.copyfile(HERE / name, app / name)
        study = self.root / 'runs_timecap_ttca/timecap_event_replay7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26'
        for name in ('reference', 'index/documents', 'index/query_replay', 'questions/replay/different',
                     'choices/replay', 'generation/plan', 'evidence/replay'):
            file = study / (name + '.json')
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text('{}')
        (app / 'run.sh').write_text('echo "$*" >> "$TRACE.calls"\n'
              'if [[ "$1" == "check_query_index.py" && "$BAD" == yes ]];then exit 1;fi\n')
        cmd = ['bash', app / 'stage.sh', 'replay', '1']
        calls = self.trace.with_suffix('.calls')
        for error in ('yes', 'no'):
            out = subprocess.run(cmd, env={**self.env, 'BAD': error}, capture_output=True, timeout=10)
            self.assertEqual(out.returncode, int(error == 'yes'))
            self.assertFalse(self.trace.exists())
            expected = ['check_query_index.py replay']
            if error == 'no':
                expected += ['replay_language.py replay chosen', 'replay_retrieve.py search replay',
                             'replay_audit.py replay']
            self.assertEqual(calls.read_text().splitlines(), expected)
            calls.unlink()


if __name__ == '__main__':
    unittest.main()
