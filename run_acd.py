#!/usr/bin/env python3
"""Run the original ACD evaluator and append verified episode scores to CSV."""

import argparse
import contextlib
import csv
from datetime import datetime
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean, stdev
import subprocess
import sys
import traceback
import uuid
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/acd-qwen3-8b-runtime"
REDS = (
    "FiniteStateRedAgent", "AggressiveFSMAgent", "StealthyFSMAgent",
    "ImpactFSMAgent", "DegradeServiceFSMAgent",
)
TEAMS = ("hybrid", "all_llm", "all_rl", "no_blue")
CSV_FIELDS = (
    "run_id", "evaluation_start", "evaluation_end", "team", "red_agent",
    "backend", "model_name", "model_revision", "model_config_sha256",
    "source_commit", "source_sha256", "seed", "episode_index", "joint_return",
    "run_mean_return", "run_stdev_return", "episodes", "episode_length",
    "simulator_steps", "episode_seconds", "evaluation_seconds", "output_dir",
)
REWARD_LINE = re.compile(r"^\s*total reward:\s*(\S+)\s*$")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append_csv(path, rows):
    """Lock the CSV, check its schema, and append each output/episode only once."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{key: str(row.get(key, "")) for key in CSV_FIELDS} for row in rows]
    with path.open("a+", encoding="utf-8", newline="") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        reader = csv.DictReader(stream)
        if reader.fieldnames is not None and reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(f"CSV 열 구성이 다릅니다. 새 CSV 경로를 지정하세요: {path}")
        existing = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"손상된 CSV 행이 있습니다: {path}")
            key = (row["output_dir"], row["episode_index"])
            if key in existing:
                raise ValueError(f"이미 중복된 CSV 행이 있습니다: {key}")
            existing[key] = row
        pending = []
        for row in rows:
            key = (row["output_dir"], row["episode_index"])
            if key in existing:
                if existing[key] != row:
                    raise ValueError(f"같은 에피소드의 기존 기록과 값/조건이 다릅니다: {key}")
                continue
            existing[key] = row
            pending.append(row)
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        if reader.fieldnames is None:
            writer.writeheader()
        writer.writerows(pending)
        stream.flush()
        os.fsync(stream.fileno())
    return len(pending)


def callback_stats(directory, episodes):
    """Read the optional logging-only callback; never infer actual steps from 500."""
    path = directory / "callback.jsonl"
    if not path.exists():
        return {}
    stats = {}
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            episode = event["episode"]
            if event["event"] == "reset":
                if episode in stats or event["simulator_step"] != 0:
                    raise ValueError("callback의 에피소드 reset 기록이 올바르지 않습니다")
                stats[episode] = {"steps": 0, "start": event["unix_time"], "seconds": 0}
            elif event["event"] == "step":
                item = stats[episode]
                if event["simulator_step"] != item["steps"] + 1:
                    raise ValueError("callback에서 환경 step이 한 번에 1씩 증가하지 않았습니다")
                item["steps"] += 1
                item["seconds"] = event["unix_time"] - item["start"]
    if set(stats) != set(range(episodes)):
        raise ValueError("callback의 에피소드 수와 summary.json이 다릅니다")
    return stats


def result_rows(directory, metadata):
    directory = Path(directory).resolve()
    execution = directory / "execution.json"
    if execution.exists():
        original = json.loads(execution.read_text())
        if original.get("status") != "completed":
            raise ValueError("완료되지 않은 실행은 성능 CSV에 등록하지 않습니다")
        for key, source_key in (("team", "team"), ("red_agent", "red")):
            if source_key in original and metadata[key] != original[source_key]:
                raise ValueError(f"등록 조건 {key}이 기존 execution.json과 다릅니다")
    if metadata.get("status", "completed") != "completed":
        raise ValueError("완료되지 않은 실행은 성능 CSV에 등록하지 않습니다")
    summary = json.loads((directory / "summary.json").read_text())
    parameters = summary["parameters"]
    episodes = parameters["max_episodes"]
    if not isinstance(episodes, int) or episodes < 2:
        raise ValueError("원본 평가기의 표본 표준편차 계산에는 에피소드가 2개 이상 필요합니다")
    returns = []
    with (directory / "full.txt").open() as stream:
        for line in stream:
            match = REWARD_LINE.fullmatch(line)
            if match:
                returns.append(float(match[1]))
    if len(returns) != episodes or not all(math.isfinite(value) for value in returns):
        raise ValueError("full.txt의 에피소드 점수 수/값이 올바르지 않습니다")
    for name, value in (("mean", mean(returns)), ("stdev", stdev(returns))):
        if not math.isclose(value, float(summary["reward"][name]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"full.txt의 점수와 summary.json의 {name}이 다릅니다")
    # datetime.timedelta can include a day prefix on long evaluations.
    elapsed_text = summary["time"]["elapsed"]
    days = 0
    if ", " in elapsed_text:
        day_part, elapsed_text = elapsed_text.split(", ", 1)
        days = int(day_part.split()[0])
    hours, minutes, seconds = elapsed_text.split(":")
    elapsed = days * 86400 + int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    stats = callback_stats(directory, episodes)
    common = {key: metadata.get(key, "") for key in CSV_FIELDS}
    common.update(
        run_id=metadata.get("run_id", "import-" + hashlib.sha256(str(directory).encode()).hexdigest()[:20]),
        evaluation_start=summary["time"]["start"], evaluation_end=summary["time"]["end"],
        seed=parameters["seed"], episodes=episodes, episode_length=parameters["episode_length"],
        run_mean_return=summary["reward"]["mean"], run_stdev_return=summary["reward"]["stdev"],
        evaluation_seconds=elapsed, output_dir=str(directory),
    )
    rows = []
    for index, reward in enumerate(returns):
        item = stats.get(index, {})
        rows.append(dict(common, episode_index=index, joint_return=reward,
                         simulator_steps=item.get("steps", ""), episode_seconds=item.get("seconds", "")))
    return rows


def verify_runtime(runtime):
    """Reject stale copies of the ACD overlay before allocating model memory."""
    if not (runtime / "CybORG/Evaluation/evaluation.py").is_file():
        raise ValueError(f"원본 CAGE 평가기를 찾을 수 없습니다. --runtime을 확인하세요: {runtime}")
    hashes = {}
    for source in sorted((PROJECT / "CybORG").rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
            continue
        relative = source.relative_to(PROJECT)
        target = runtime / relative
        digest = sha256(source)
        if not target.is_file() or sha256(target) != digest:
            raise ValueError(f"실행 환경의 ACD 파일이 다릅니다: {relative}. RUN_ACD.md의 동기화 방법을 확인하세요.")
        hashes[str(relative)] = digest
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def evaluate(args, directory, metadata):
    """Select a native team/Red and delegate the entire loop to run_evaluation."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.runtime))
    os.environ["CAGE4_MODEL_CONFIG"] = str(args.model_config)
    os.environ.pop("CAGE4_PROMPTS_CONFIG", None)
    os.environ["ACD_CALLBACK_LOG"] = str(directory / "callback.jsonl")
    for key, value in {"WEAVE_DISABLED": "true", "WANDB_MODE": "disabled",
                       "TOKENIZERS_PARALLELISM": "false", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}.items():
        os.environ.setdefault(key, value)
    if (CACHE / "hf-hub").is_dir():
        os.environ.setdefault("HF_HUB_CACHE", str(CACHE / "hf-hub"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import numpy as np
    import torch
    import wandb
    import yaml
    from CybORG.Agents.LLMAgents.config import config_vars

    model_config = yaml.safe_load(args.model_config.read_text())
    uses_llm = args.team in ("hybrid", "all_llm")
    if uses_llm and model_config["backend"] == "huggingface" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다. hf-venv Python과 CUDA_VISIBLE_DEVICES를 확인하세요.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    config_vars.ALL_LLM_AGENTS = args.team == "all_llm"
    config_vars.NO_LLM_AGENTS = not uses_llm
    metadata.update(backend=model_config["backend"] if uses_llm else "none",
                    model_name=model_config["model_name"] if uses_llm else "none",
                    model_config=model_config,
                    packages={"torch": torch.__version__, "numpy": np.__version__})
    wandb.init(project="acd-local-evaluation", mode="disabled")
    try:
        from CybORG.Evaluation import evaluation
        red_module = importlib.import_module("CybORG.Agents.SimpleAgents." + args.red)
        evaluation.FiniteStateRedAgent = getattr(red_module, args.red)
        submission = evaluation.load_submission(str(PROJECT / "CybORG/Evaluation/Cybermonics"))
        if args.team == "no_blue":
            from CybORG.Agents import SleepAgent
            submission.AGENTS = {f"blue_agent_{i}": SleepAgent() for i in range(5)}
        if uses_llm:
            llm = next(agent for agent in submission.AGENTS.values() if hasattr(agent, "policy"))
            backend = llm.policy.model_manager.model_backend
            metadata["backend_class"] = type(backend).__name__
            model = getattr(backend, "model", None)
            metadata["model_revision"] = getattr(getattr(model, "config", None), "_commit_hash", "") or ""
        metadata["evaluator_sha256"] = sha256(Path(evaluation.__file__))
        evaluation.run_evaluation(submission, str(directory), max_eps=args.episodes, seed=args.seed)
    finally:
        wandb.finish()


def run(args):
    if args.episodes < 2:
        raise ValueError("--episodes는 2 이상이어야 합니다 (원본 평가기의 stdev 조건)")
    args.runtime = args.runtime.expanduser().resolve()
    args.model_config = args.model_config.expanduser().resolve()
    source_hash = verify_runtime(args.runtime)
    config_hash = sha256(args.model_config)
    identifier = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%dT%H%M%S%z")
    identifier += f"-{args.team}-{args.red}-{uuid.uuid4().hex[:8]}"
    directory = args.output_root.expanduser().resolve() / identifier
    directory.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True, capture_output=True)
    metadata = dict(run_id=identifier, status="running", team=args.team, red_agent=args.red,
                    source_commit=commit.stdout.strip() if commit.returncode == 0 else "",
                    source_sha256=source_hash, model_config_sha256=config_hash,
                    runner_sha256=sha256(Path(__file__)),
                    episodes_requested=args.episodes, seed=args.seed, runtime=str(args.runtime),
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    manifest = directory / "measurement.json"
    save_json(manifest, metadata)
    print(f"원본 평가 시작: {directory}\n진행 로그: {directory / 'evaluation.log'}", flush=True)
    with (directory / "evaluation.log").open("w", buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                evaluate(args, directory, metadata)
            metadata["status"] = "completed"
        except BaseException as error:
            metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
            traceback.print_exc(file=log)
            raise
        finally:
            save_json(manifest, metadata)
    added = append_csv(args.csv, result_rows(directory, metadata))
    metadata.update(csv=str(args.csv.resolve()), csv_rows_added=added)
    save_json(manifest, metadata)
    print(f"평가 완료: CSV {added}행 추가 → {args.csv.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--csv", type=Path, default=PROJECT / "performance.csv")
    commands.add_parser("init", parents=[common], help="빈 CSV 헤더 생성 (기존 데이터 보존)")
    execute = commands.add_parser("run", parents=[common], help="원본 평가 실행 후 에피소드별 CSV 누적")
    execute.add_argument("--team", choices=TEAMS, default="hybrid")
    execute.add_argument("--red", choices=REDS, default=REDS[0])
    execute.add_argument("--episodes", type=int, default=2)
    execute.add_argument("--seed", type=int, default=42069)
    execute.add_argument("--runtime", type=Path, default=Path(os.environ.get("ACD_RUNTIME", CACHE / "cage-challenge-4")))
    execute.add_argument("--model-config", type=Path, default=PROJECT / "CybORG/Agents/LLMAgents/config/model/qwen3-8b.yml")
    execute.add_argument("--output-root", type=Path, default=PROJECT.parent / "acd_results/hf-direct")
    record = commands.add_parser("record", parents=[common], help="기존 summary.json/full.txt를 검증해 CSV 등록")
    record.add_argument("directory", type=Path)
    record.add_argument("--team", choices=TEAMS)
    record.add_argument("--red", choices=REDS)
    record.add_argument("--backend", help="과거 결과는 당시 backend를 명시 (예: openai-local-transformers)")
    record.add_argument("--model-name")
    record.add_argument("--model-revision", default="")
    record.add_argument("--model-config-sha256", default="")
    record.add_argument("--source-commit", default="")
    record.add_argument("--source-sha256", default="")
    args = parser.parse_args()
    args.csv = args.csv.expanduser().resolve()
    try:
        if args.command == "run":
            run(args)
        elif args.command == "init":
            append_csv(args.csv, [])
            print(f"CSV 준비 완료: {args.csv.resolve()}")
        else:
            directory = args.directory.expanduser().resolve()
            manifest = directory / "measurement.json"
            if manifest.exists():
                metadata = json.loads(manifest.read_text())
                for option, key in (("team", "team"), ("red", "red_agent"), ("backend", "backend"),
                                    ("model_name", "model_name"), ("model_revision", "model_revision"),
                                    ("source_commit", "source_commit"), ("source_sha256", "source_sha256"),
                                    ("model_config_sha256", "model_config_sha256")):
                    value = getattr(args, option)
                    if value and value != metadata.get(key):
                        raise ValueError(f"--{option.replace('_', '-')} 값이 measurement.json과 다릅니다")
            else:
                if not all((args.team, args.red, args.backend, args.model_name)):
                    raise ValueError("measurement.json이 없는 과거 결과에는 --team, --red, --backend, --model-name이 필요합니다")
                metadata = dict(team=args.team, red_agent=args.red, backend=args.backend,
                                model_name=args.model_name, model_revision=args.model_revision,
                                model_config_sha256=args.model_config_sha256, source_commit=args.source_commit,
                                source_sha256=args.source_sha256)
            count = append_csv(args.csv, result_rows(directory, metadata))
            print(f"CSV {count}행 추가 (기존 동일 기록은 건너뜀): {args.csv.resolve()}")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.exit(1, f"오류: {error}\n")


if __name__ == "__main__":
    main()
