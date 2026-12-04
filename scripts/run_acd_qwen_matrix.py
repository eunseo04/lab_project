"""Evaluate Qwen ACD teams on an unoccupied GPU, or save the resource deferral."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import pwd
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.config import load, validate, seed_exposure_history
from research.client import ModelClient
from research.progress import atomic_json, digest, implementation_identity
from scripts.run_campaign import (available_gpus, process_identity, cleanup_owned,
                                  verify_release)


def gpu_snapshot(*, allow_shared=False):
    free, rows = available_gpus(21000, allow_shared=allow_shared)
    totals = subprocess.run(['nvidia-smi','--query-gpu=index,memory.total',
                             '--format=csv,noheader,nounits'],
                            text=True,capture_output=True,check=True)
    total_by_index = {int(a.strip()): int(b.strip()) for a, b in
                      (line.split(',') for line in totals.stdout.splitlines() if line.strip())}
    for row in rows:
        row['total_mib'] = total_by_index[row['gpu']]
        row["compute_processes"] = []
        for pid in row["compute_pids"]:
            try:
                uid = (Path("/proc") / str(pid)).stat().st_uid
                owner = pwd.getpwuid(uid).pw_name
            except (OSError, KeyError):
                owner = "unknown"
            row["compute_processes"].append({"pid": pid, "owner": owner})
    return free, rows


def matrix(config, output, *, compositions=('hybrid', 'all_llm'), reds=None):
    jobs = []
    for composition in compositions:
        for red in reds or ("finite", "aggressive", "stealthy", "impact", "degrade"):
            case = validate({**deepcopy(config), "composition": composition, "red": red})
            directory = output / "runs" / f"{composition}-{red}"
            path = output / "configs" / f"{composition}-{red}.json"
            jobs.append({"id": f"{composition}-{red}", "config": case,
                         "config_path": str(path), "output": str(directory)})
    return jobs


def run_matrix(output, *, execute=False, resume=False, port=8418,
               experiment='acd', reds=None, seeds=None, allow_shared_gpu=False):
    output = Path(output).resolve()
    config = load(ROOT / ('research_configs/rollout-B0.yaml' if experiment == 'B0'
                          else 'research_configs/acd-qwen3-8b.yaml'))
    if experiment == 'B0':
        config['evolution']['enabled'] = False
        seeds = seeds or [2026120410, 2026120411]
        reds = reds or ['stealthy', 'impact', 'degrade']
    if seeds is not None:
        config.update(eval_seed=seeds[0], eval_seeds=seeds, episodes=len(seeds), seed_use='reproduction')
    config = validate(config)
    config["model"]["endpoint"] = f"http://127.0.0.1:{port}"
    jobs = matrix(config, output, compositions=('hybrid',) if experiment == 'B0'
                  else ('hybrid', 'all_llm'), reds=reds)
    planned = sum(j['config']['episodes'] for j in jobs)
    protocol = {"schema": "acd-qwen-matrix-v1", "jobs": jobs,
                "experiment": experiment, "config_digest": digest(config), "planned_episodes": planned,
                "implementation_sha256": implementation_identity(ROOT),
                "reuse_historical_controlled_results": False,
                "gpu_policy": ("Shared GPU allowed; at least 21000 MiB free; allocator limited to free memory minus 512 MiB"
                               if allow_shared_gpu else "No existing compute PIDs and at least 21000 MiB free"),
                "paper_scores_reproduced": False,
                "limitations": ["Public KEEP communication projection is retained.",
                    "Local validated parser and single joint-step bridge are retained.",
                    "Qwen non-thinking generation is capped at 192 tokens.",
                    "The paper does not publish the original scenario seeds."]}
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if not resume or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Existing matrix requires --resume and an identical protocol")
    else:
        exposed = set(seed_exposure_history(ROOT / 'research_outputs')['exposed_seeds'])
        if experiment == 'B0' and exposed.intersection(config['eval_seeds']):
            raise ValueError('Fresh B0 evaluation seeds have already been exposed')
        atomic_json(protocol_path, protocol)
    for job in jobs:
        atomic_json(Path(job["config_path"]), job["config"])
    if not execute:
        return {"status": "planned", "planned_episodes": planned}
    entries, completed = [], []
    began = time.time()
    invocation = output / "attempts" / str(time.time_ns())
    status = "failed"
    error = None
    try:
        free, rows = gpu_snapshot(allow_shared=allow_shared_gpu)
        weight_bytes = sum(v['bytes'] for k, v in json.loads(
            (ROOT / 'research_models.lock.json').read_text())['policy']['files'].items()
            if k.endswith('.safetensors'))
        atomic_json(invocation / "resource_preflight.json", {"gpu_rows": rows,
                    "eligible_gpus": free, "observed_unix": time.time(),
                    "allow_shared_gpu": allow_shared_gpu, "minimum_free_mib": 21000,
                    "policy_weight_bytes": weight_bytes,
                    "aggregate_free_mib": sum(r['free_mib'] for r in rows)})
        if not free:
            status = "deferred_insufficient_gpu_memory" if allow_shared_gpu else "deferred_no_free_gpu"
            return {"status": status, "new_qwen_episodes": 0}
        chosen = min(free, key=lambda row: (bool(row['compute_pids']), -row['free_mib']))
        allowed_existing = set(chosen['compute_pids']) if allow_shared_gpu else set()
        # A second check also rejects a GPU claimed after the initial preflight.
        free_again, _ = gpu_snapshot(allow_shared=allow_shared_gpu)
        if chosen["gpu"] not in {r["gpu"] for r in free_again}:
            status = "deferred_gpu_became_occupied"
            return {"status": status, "new_qwen_episodes": 0}
        chosen = next(r for r in free_again if r['gpu'] == chosen['gpu'])
        allowed_existing = set(chosen['compute_pids']) if allow_shared_gpu else set()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(chosen["gpu"]),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"}
        with (invocation / "qwen.log").open("w") as log:
            server_command = [str(ROOT / ".model-venv/bin/python"), "research/model_server.py",
                "--model", str(ROOT / "models/policy"), "--encoder", str(ROOT / "models/encoder"),
                "--revision", config["model"]["revision"], "--port", str(port)]
            if allow_shared_gpu:
                fraction = (chosen['free_mib'] - 512) / chosen['total_mib']
                server_command += ['--cuda-memory-fraction', str(fraction)]
            server = subprocess.Popen(server_command,
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            entry = process_identity(server.pid, wait_seconds=1)
            if entry is None:
                raise RuntimeError("Model server exited before its ownership could be recorded")
            entries.append({**entry, "port": port})
            atomic_json(invocation / "owned_processes.json", entries)
            deadline = time.monotonic() + 300
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Model server exited; inspect qwen.log")
                try:
                    identity = ModelClient(config["model"]).identity
                    if identity.get("dtype") != "bfloat16":
                        raise RuntimeError("Qwen BF16 is required")
                    atomic_json(invocation / "model_identity.json", identity)
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Qwen did not become ready within 300 seconds")
                    time.sleep(1)
            for job in jobs:
                _, current = gpu_snapshot(allow_shared=allow_shared_gpu)
                row = next(r for r in current if r["gpu"] == chosen["gpu"])
                if set(row["compute_pids"]) - {server.pid} - allowed_existing:
                    raise RuntimeError("Another compute process appeared on the selected GPU")
                command = [str(ROOT / ".venv/bin/python"), "-m", "research", "evaluate", "--config", job["config_path"],
                           "--output", job["output"]]
                if (Path(job["output"]) / "manifest.json").exists():
                    command.append("--resume")
                with (invocation / f"{job['id']}.log").open("w") as worker_log:
                    worker_env = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true",
                        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                    worker = subprocess.Popen(command, cwd=ROOT, env=worker_env, stdout=worker_log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                    worker_entry = process_identity(worker.pid, wait_seconds=1)
                    if worker_entry:
                        entries.append(worker_entry)
                        atomic_json(invocation / "owned_processes.json", entries)
                    if worker.wait() != 0:
                        raise RuntimeError("Evaluation failed: " + job["id"])
                completed.append(job["id"])
                print("Completed " + job["id"], flush=True)
        status = "completed"
        return {"status": status, "completed_jobs": completed}
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        stopped = [cleanup_owned(entry) for entry in reversed(entries)]
        atomic_json(invocation / "cleanup.json", {"stopped": stopped, **verify_release(entries)})
        actual = []
        for job in jobs:
            for path in Path(job["output"]).glob("episode-????.json"):
                value = json.loads(path.read_text())
                if value.get("status") == "completed" and value.get("kind") == "real_cage4":
                    actual.append({"path": str(path), "seed": value["seed"],
                                   "joint_return": value["joint_return"]})
        result = {"status": status, "error": error, "completed_jobs_this_invocation": completed,
                  "completed_episodes_in_matrix": len(actual), "episodes": actual,
                  "gpu_seconds_this_invocation": time.time() - began if entries else 0,
                  "attempt": str(invocation)}
        atomic_json(invocation / "completion.json", result)
        atomic_json(output / "completion.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--port", type=int, default=8418)
    parser.add_argument('--experiment', choices=('acd', 'B0'), default='acd')
    parser.add_argument('--reds', nargs='+', choices=('finite','aggressive','stealthy','impact','degrade'))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--allow-shared-gpu', action='store_true',
                        help='Use an occupied GPU only when enough memory remains for the unchanged BF16 model')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Matrix interrupted; cleaning owned processes")
    signal.signal(signal.SIGTERM, interrupted)
    result = run_matrix(args.output, execute=args.execute, resume=args.resume, port=args.port,
        experiment=args.experiment, reds=args.reds, seeds=args.seeds, allow_shared_gpu=args.allow_shared_gpu)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in ("planned", "completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
