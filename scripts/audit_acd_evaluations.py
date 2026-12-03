"""Verify saved CAGE4 episodes and inventory ACD coverage without model inference."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REDS = ("finite", "aggressive", "stealthy", "impact", "degrade")
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def relative(path, root):
    return str(path.resolve().relative_to(root.resolve()))


def verify_trace(path, episode, composition):
    """Recompute team reward once per tick and check every actor and policy slot."""
    raw = path.read_bytes()
    digest = sha256(raw)
    if digest != episode.get("trace_sha256"):
        raise ValueError("Trace SHA256 missing or mismatched")
    roles = {f"blue_agent_{i}": "llm" if composition == "all_llm" or
             composition == "hybrid" and i == 4 else
             "sleep" if composition == "no_blue" else "rl" for i in range(5)}
    ticks = defaultdict(dict)
    invoked = Counter()
    for line in raw.splitlines():
        row = json.loads(line)
        step, agent = row["step"], row["agent"]
        if row["seed"] != episode["seed"] or agent not in roles:
            raise ValueError("Wrong trace seed or agent")
        if row["policy"] != roles[agent] or agent in ticks[step]:
            raise ValueError("Wrong policy role or duplicate actor/tick")
        ticks[step][agent] = (row["joint_reward"], row["score_included"], row["terminal"])
        if row["policy"] == "llm" and row.get("policy_invoked"):
            invoked[agent] += 1
    steps = episode["joint_transitions"]
    if set(ticks) != set(range(steps)):
        raise ValueError("Missing or unexpected transition")
    rewards, raw_rewards, scored = [], [], 0
    for step in range(steps):
        actors = ticks[step]
        if set(actors) != set(roles) or len(set(actors.values())) != 1:
            raise ValueError("Incomplete actors or inconsistent shared reward/terminal flags")
        reward, included, terminal = next(iter(actors.values()))
        if terminal != (step == steps - 1):
            raise ValueError("Unexpected terminal flag")
        raw_rewards.append(reward)
        rewards.append(reward if included else 0)
        scored += bool(included)
    if (sum(rewards) != episode["joint_return"] or scored != episode["scored_transitions"] or
            rewards != episode["scored_step_rewards"]):
        raise ValueError("Official reward arithmetic differs from recorded result")
    if episode.get("raw_joint_rewards") != raw_rewards:
        raise ValueError("Raw reward series differs from trace")
    if "raw_joint_return" in episode and sum(raw_rewards) != episode["raw_joint_return"]:
        raise ValueError("Raw team return differs from trace")
    return {"trace_sha256": digest, "trace_rows": len(raw.splitlines()),
            "llm_invocations": dict(invoked), "team_reward_verified": True}


def audit(root=ROOT, outputs=None):
    root = Path(root).resolve()
    outputs = Path(outputs) if outputs is not None else root / "research_outputs"
    episodes, aliases, partials, excluded, failures = [], [], [], [], []
    seen = {}
    manifests = sorted(outputs.rglob("manifest.json"))
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        config = manifest.get("config", {})
        if not config.get("composition"):
            continue
        for path in sorted(manifest_path.parent.glob("episode-????.json")):
            episode = read_json(path)
            label = relative(path, root)
            if (episode.get("kind") != "real_cage4" or episode.get("status") != "completed" or
                    episode.get("unit_test_fixture_only")):
                excluded.append({"path": label, "reason": "not_completed_real_cage4"})
                continue
            trace_path = path.with_suffix(".jsonl")
            try:
                verified = verify_trace(trace_path, episode, config["composition"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures.append({"path": label, "reason": str(exc)})
                continue
            identity = episode.get("model_identity") or {}
            interface = {key: config.get(key, default) for key, default in (
                ("communication", "paper_projected_keep"),
                ("communication_encoder", "legacy_local_v1"), ("profile", "controlled-comparison"),
                ("action_contract", "legacy"), ("behavior_context", "legacy"),
                ("skip_busy_policy", True))}
            item = {"path": label, "manifest": relative(manifest_path, root),
                    "episode_sha256": sha256(path.read_bytes()),
                    "manifest_sha256": sha256(manifest_path.read_bytes()),
                    "stage": manifest.get("stage"), "arm": config.get("arm"),
                    "label": config.get("comparison_id", config.get("arm")),
                    "version": config.get("experiment_version", "unspecified"),
                    "composition": config["composition"], "red": config["red"],
                    "evaluation_role": config.get("evaluation_role", "eval"),
                    "generation": {k: config.get("model", {}).get(k) for k in
                                   ("temperature", "max_tokens")},
                    "implementation_manifest_sha256": sha256(json.dumps(
                        manifest.get("implementation_sha256", {}), sort_keys=True).encode()),
                    **{k: episode[k] for k in ("seed", "joint_return", "steps_requested",
                       "joint_transitions", "scored_transitions", "execution_time_s")},
                    "model": {k: identity.get(k) for k in (
                        "model", "revision", "dtype", "weights_frozen", "backend")},
                    "interface": interface, **verified}
            key = (item["trace_sha256"], item["seed"])
            if key in seen:
                aliases.append({"path": label, "same_trace_as": seen[key],
                                "counts_as_new_episode": False})
            else:
                seen[key] = label
                episodes.append(item)
        for path in sorted(manifest_path.parent.glob("episode-????.partial.jsonl")):
            with path.open() as stream:
                first = next((json.loads(line) for line in stream if line.strip()), {})
            partials.append({"path": relative(path, root), "seed": first.get("seed"),
                             "composition": config["composition"], "red": config["red"],
                             "counts_as_completed": False})

    baseline = [e for e in episodes if e["arm"] == "E0" and e["stage"] == "eval" and
                e["evaluation_role"] not in ("rollout", "collection") and
                e["steps_requested"] == 500 and e["joint_transitions"] == 499 and
                e["scored_transitions"] == 498 and e["model"]["model"] == MODEL and
                e["model"]["revision"] == REVISION and e["model"]["dtype"] == "bfloat16" and
                e["model"]["weights_frozen"] is True]
    coverage = []
    for composition in ("hybrid", "all_llm"):
        for red in REDS:
            group = [e for e in baseline if e["composition"] == composition and e["red"] == red]
            coverage.append({"composition": composition, "red": red,
                             "verified_completed_episodes": len(group),
                             "seeds": sorted({e["seed"] for e in group}),
                             "paper_prompt_episodes": sum(e["interface"]["profile"] == "paper-compatible" and
                                 e["interface"]["action_contract"] == "legacy" and
                                 e["interface"]["behavior_context"] == "legacy" and
                                 e["interface"]["skip_busy_policy"] is False for e in group),
                             "paths": [e["path"] for e in group]})
    # Do not pool different prompts/encoders/versions or different evaluation seeds.
    groups = defaultdict(list)
    for e in baseline:
        key = (e["version"], e["composition"], e["red"],
               json.dumps(e["interface"], sort_keys=True),
               json.dumps(e["generation"], sort_keys=True), e["implementation_manifest_sha256"])
        groups[key].append(e)
    summaries = []
    for (version, composition, red, interface, generation, implementation), items in sorted(groups.items()):
        if len({e["seed"] for e in items}) != len(items):
            failures.append({"group": [version, composition, red],
                             "reason": "Repeated seed has different traces; no pooled summary"})
            continue
        values = [e["joint_return"] for e in items]
        summaries.append({"version": version, "composition": composition, "red": red,
                          "interface": json.loads(interface), "n": len(items),
                          "generation": json.loads(generation),
                          "implementation_manifest_sha256": implementation,
                          "seeds": [e["seed"] for e in items], "returns": values,
                          "mean_return": mean(values),
                          "sample_stdev": stdev(values) if len(values) > 1 else None,
                          "mean_episode_seconds": mean(e["execution_time_s"] for e in items)})
    return {"schema": "acd-episode-audit-v1", "audited_at_kst":
            datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "scope": "Saved local episode records and raw trace arithmetic; no new Qwen inference.",
            "passed": not failures, "manifests_scanned": len(manifests),
            "verified_unique_episodes": len(episodes), "duplicate_copies": aliases,
            "baseline_coverage": coverage, "baseline_summaries": summaries,
            "episodes": episodes, "incomplete_episodes": partials,
            "excluded": excluded, "verification_failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path; previous audits must remain unchanged")
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "verified_unique_episodes",
                    "baseline_coverage", "verification_failures")}, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
