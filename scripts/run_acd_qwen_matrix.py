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
from research.config import load, validate
from research.client import ModelClient
from research.progress import atomic_json, digest, implementation_identity
from scripts.run_campaign import (available_gpus, process_identity, cleanup_owned,
                                  verify_release)


def gpu_snapshot():
    free, rows = available_gpus(21000)
    for row in rows:
        row["compute_processes"] = []
        for pid in row["compute_pids"]:
            try:
                uid = (Path("/proc") / str(pid)).stat().st_uid
                owner = pwd.getpwuid(uid).pw_name
            except (OSError, KeyError):
                owner = "unknown"
            row["compute_processes"].append({"pid": pid, "owner": owner})
    return free, rows


def matrix(config, output):
    jobs = []
    for composition in ("hybrid", "all_llm"):
        for red in ("finite", "aggressive", "stealthy", "impact", "degrade"):
            case = validate({**deepcopy(config), "composition": composition, "red": red})
            directory = output / "runs" / f"{composition}-{red}"
            path = output / "configs" / f"{composition}-{red}.json"
            jobs.append({"id": f"{composition}-{red}", "config": case,
                         "config_path": str(path), "output": str(directory)})
    return jobs


def run_matrix(output, *, execute=False, resume=False, port=8418):
    output = Path(output).resolve()
    config = load(ROOT / "research_configs/acd-qwen3-8b.yaml")
    config["model"]["endpoint"] = f"http://127.0.0.1:{port}"
    jobs = matrix(config, output)
    protocol = {"schema": "acd-qwen-matrix-v1", "jobs": jobs,
                "config_digest": digest(config), "planned_episodes": 20,
                "implementation_sha256": implementation_identity(ROOT),
                "reuse_historical_controlled_results": False,
                "gpu_policy": "No existing compute PIDs and at least 21000 MiB free",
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
        atomic_json(protocol_path, protocol)
    for job in jobs:
        atomic_json(Path(job["config_path"]), job["config"])
    if not execute:
        return {"status": "planned", "planned_episodes": 20}
    entries, completed = [], []
    began = time.time()
    invocation = output / "attempts" / str(time.time_ns())
    status = "failed"
    error = None
    try:
        free, rows = gpu_snapshot()
        atomic_json(invocation / "resource_preflight.json", {"gpu_rows": rows,
                    "eligible_gpus": free, "observed_unix": time.time()})
        if not free:
            status = "deferred_no_free_gpu"
            return {"status": status, "new_qwen_episodes": 0}
        chosen = free[0]
        # A second check also rejects a GPU claimed after the initial preflight.
        free_again, _ = gpu_snapshot()
        if chosen["gpu"] not in {r["gpu"] for r in free_again}:
            status = "deferred_gpu_became_occupied"
            return {"status": status, "new_qwen_episodes": 0}
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(chosen["gpu"]),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"}
        with (invocation / "qwen.log").open("w") as log:
            server_command = [str(ROOT / ".model-venv/bin/python"), "research/model_server.py",
                "--model", str(ROOT / "models/policy"), "--encoder", str(ROOT / "models/encoder"),
                "--revision", config["model"]["revision"], "--port", str(port)]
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
                _, current = gpu_snapshot()
                row = next(r for r in current if r["gpu"] == chosen["gpu"])
                if set(row["compute_pids"]) - {server.pid}:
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
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Matrix interrupted; cleaning owned processes")
    signal.signal(signal.SIGTERM, interrupted)
    result = run_matrix(args.output, execute=args.execute, resume=args.resume, port=args.port)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in ("planned", "completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
