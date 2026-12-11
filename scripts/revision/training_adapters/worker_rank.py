"""Run the median-ordering ablation using the verified canonical OOF or LOCO stages."""
import json
import os
import sys
import traceback
from pathlib import Path

from rank_value import MEDIAN_SHA

ROOT = Path(__file__).resolve().parents[1]
key = sys.argv[1]
config = ROOT / "jobs" / f"{key}.json"
job = json.loads(config.read_text())
assert key == job["key"] and job["group"] == "G1-rank"
if job["design"] == "OOF":
    import worker_ablations as canonical
else:
    import worker_loco as canonical

run = ROOT / "runs" / key
run.mkdir()
for name in ("training/log1p", "training/scale", "prediction", "logs"):
    (run / name).mkdir(parents=True)
start = canonical.now()
identity = dict(job=job, pjm_jobid=os.getenv("PJM_JOBID"), started_at_jst=start.isoformat(), hostname=os.uname().nodename)
timings, resources = [], []
try:
    assert start.date() == canonical.DEADLINE.date()
    assert (canonical.DEADLINE - start).total_seconds() > job["wall_minutes"] * 60 + 60
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_properties(0)
    identity.update(gpu_type=gpu.name, gpu_memory_bytes=gpu.total_memory,
                    torch=torch.__version__, cuda=torch.version.cuda, python=sys.version)
    canonical.put(run / "environment.json", identity)
    median = ROOT / "reference/mouse_gene_median_dictionary.pkl"
    gate_path = ROOT / "reference/rank_input_gate.json"
    gate = json.loads(gate_path.read_text())
    assert canonical.sha(median) == MEDIAN_SHA and gate["status"] == "PASS" and gate["sample_count"] == 24
    assert gate["dictionary_sha256"] == MEDIAN_SHA
    adapter = ROOT / "code/adapt_rank.py"
    canonical.put(run / "provenance.json", dict(input_manifest_sha256=canonical.manifest_checks(),
        official_median_sha256=MEDIAN_SHA, input_gate_sha256=canonical.sha(gate_path),
        rank_protocol_sha256=canonical.sha(ROOT / "rank_value_protocol.json"), job_config_sha256=canonical.sha(config),
        worker_sha256=canonical.sha(Path(__file__)), canonical_worker_sha256=canonical.sha(Path(canonical.__file__)),
        adapter_sha256=canonical.sha(adapter), ordering_sha256=canonical.sha(ROOT / "code/rank_value.py")))
    train, test = canonical.subsets(job["fold"])
    _, commands = canonical.commands(job, run)
    wrapped = [(label, [command[0], str(adapter), str(median), *command[1:]]) for label, command in
               zip(("log1p", "scale", "inference"), commands, strict=True)]
    canonical.put(run / "commands.json", wrapped)
    for label, argv in wrapped:
        canonical.stage(label, argv, run, timings, resources)
    canonical.check_training(run, train, test, job)
    canonical.training_curves(run)
    canonical.put(run / "prediction_qc.json", canonical.predictions(run, test))
    canonical.put(run / "completion.json", dict(**identity, status="PASS", finished_at_jst=canonical.now().isoformat(),
        elapsed_seconds=(canonical.now() - start).total_seconds(), stages=timings, artifacts=canonical.artifact_list(run)))
except BaseException as error:
    canonical.put(run / "failure.json", dict(**identity, status="FAIL", finished_at_jst=canonical.now().isoformat(),
        error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(), stages=timings))
    raise
