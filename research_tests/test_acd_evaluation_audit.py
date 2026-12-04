from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from research.config import load, validate
from research.experiment import run
from scripts.audit_acd_evaluations import audit, verify_trace, MODEL, REVISION
from scripts import run_acd_qwen_matrix as matrix_runner
from test_research import TestModel, offline


def saved_episode(root, name="one", *, kind="real_cage4"):
    directory = root / "research_outputs" / name
    directory.mkdir(parents=True)
    config = {"arm": "E0", "composition": "hybrid", "red": "finite",
              "experiment_version": "test-version"}
    (directory / "manifest.json").write_text(json.dumps({"config": config, "stage": "eval"}))
    rows = [{"step": step, "agent": f"blue_agent_{agent}", "seed": 42,
             "policy": "llm" if agent == 4 else "rl", "joint_reward": -1,
             "score_included": step < 498, "terminal": step == 498,
             "policy_invoked": agent == 4} for step in range(499) for agent in range(5)]
    trace = directory / "episode-0000.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    episode = {"kind": kind, "status": "completed", "seed": 42, "steps_requested": 500,
               "joint_transitions": 499, "scored_transitions": 498, "joint_return": -498,
               "scored_step_rewards": [-1] * 498 + [0], "raw_joint_rewards": [-1] * 499,
               "raw_joint_return": -499, "execution_time_s": 1,
               "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
               "model_identity": {"model": MODEL, "revision": REVISION,
                   "dtype": "bfloat16", "weights_frozen": True, "backend": "transformers"}}
    (directory / "episode-0000.json").write_text(json.dumps(episode))
    return directory, trace, episode


def test_audit_deduplicates_copies_and_excludes_mock_and_incomplete(tmp_path):
    directory, _, _ = saved_episode(tmp_path)
    duplicate = directory.with_name("copy")
    import shutil
    shutil.copytree(directory, duplicate)
    saved_episode(tmp_path, "mock", kind="mock_test")
    (directory / "episode-0001.partial.jsonl").write_text('{"seed":43}\n')
    value = audit(tmp_path)
    assert value["passed"] and value["verified_unique_episodes"] == 1
    assert len(value["duplicate_copies"]) == 1
    assert len(value["incomplete_episodes"]) == len(value["excluded"]) == 1
    assert value["baseline_coverage"][0]["verified_completed_episodes"] == 1
    assert value["baseline_summaries"][0]["mean_return"] == -498


def test_audit_rejects_tampered_trace_and_fivefold_reward(tmp_path):
    _, trace, episode = saved_episode(tmp_path)
    with pytest.raises(ValueError, match="reward arithmetic"):
        verify_trace(trace, {**episode, "joint_return": -2490}, "hybrid")
    trace.write_text(trace.read_text().replace('"seed": 42', '"seed": 43', 1))
    value = audit(tmp_path)
    assert not value["passed"] and value["verified_unique_episodes"] == 0
    assert "SHA256" in value["verification_failures"][0]["reason"]


def test_busy_gpu_defers_without_starting_any_model_or_worker(tmp_path, monkeypatch):
    busy = [{"gpu": 0, "compute_pids": [123], "free_mib": 24000}]
    monkeypatch.setattr(matrix_runner, "gpu_snapshot", lambda **kw: ([], busy))
    monkeypatch.setattr(matrix_runner.subprocess, "Popen", lambda *a, **k:
                        pytest.fail("An occupied GPU must never start a process"))
    monkeypatch.setattr(matrix_runner, "verify_release", lambda entries:
                       {"all_owned_resources_released": entries == []})
    result = matrix_runner.run_matrix(tmp_path, execute=True)
    assert result == {"status": "deferred_no_free_gpu", "new_qwen_episodes": 0}
    completion = json.loads((tmp_path / "completion.json").read_text())
    assert completion["completed_episodes_in_matrix"] == completion["gpu_seconds_this_invocation"] == 0
    assert len(list((tmp_path / "configs").glob("*.json"))) == 10


def test_shared_gpu_with_insufficient_memory_records_fresh_b0_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix_runner, 'gpu_snapshot', lambda **kw:
        ([], [{'gpu':0,'compute_pids':[123],'free_mib':2043}]))
    monkeypatch.setattr(matrix_runner.subprocess, 'Popen', lambda *a, **k:
        pytest.fail('Insufficient VRAM must not start a model'))
    monkeypatch.setattr(matrix_runner, 'verify_release', lambda entries:
        {'all_owned_resources_released':entries == []})
    result=matrix_runner.run_matrix(tmp_path, experiment='B0', execute=True, allow_shared_gpu=True)
    assert result['status']=='deferred_insufficient_gpu_memory'
    protocol=json.loads((tmp_path/'protocol.json').read_text())
    assert protocol['planned_episodes']==6
    assert {j['config']['red'] for j in protocol['jobs']}=={'stealthy','impact','degrade'}
    assert all(j['config']['composition']=='hybrid' and j['config']['eval_seeds']==[2026120410,2026120411]
               for j in protocol['jobs'])


def test_shared_gpu_requires_enough_memory_even_when_sharing_is_authorized(monkeypatch):
    from types import SimpleNamespace
    from scripts.run_campaign import available_gpus
    def query(command, **kwargs):
        data='0, GPU-A, 22000\n1, GPU-B, 2048\n' if '--query-gpu=index,uuid,memory.free' in command else 'GPU-A, 123\nGPU-B, 456\n'
        return SimpleNamespace(stdout=data)
    monkeypatch.setattr(matrix_runner.subprocess, 'run', query)
    assert available_gpus()[0]==[]
    shared,_=available_gpus(allow_shared=True)
    assert [r['gpu'] for r in shared]==[0]


@pytest.mark.parametrize('label',['B2','B3','B3-no-support','B2-ASV','B3-selector-contract','B3-urgent-preemption'])
def test_retired_comparisons_cannot_be_registered_or_executed(label):
    from research.config import variant_config, execution_config
    with pytest.raises(ValueError,match='retired'):variant_config(label)
    with pytest.raises(ValueError,match='retired'):execution_config({'comparison_id':label}, 'eval')


def test_active_configs_keep_all_llm_and_hybrid_roles_explicit():
    from research.config import variant_config, execution_config
    from research.experiment import policy_roles
    root=Path(__file__).resolve().parents[1]
    acd_config=load(root/'research_configs/acd-qwen3-8b.yaml')
    assert set(policy_roles(acd_config['composition']).values())=={'llm'}
    for label in ('B0','B1','B4'):
        config=execution_config(variant_config(label),'eval')
        assert list(policy_roles(config['composition']).values()).count('rl')==4
    assert variant_config('B4')['evolution']['rollout_verification']


def test_b4_campaign_does_not_implicitly_train_retired_b2(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import run_campaign as campaign
    plan={'purpose':'reproduction','train':[2026120420,2026120421],
          'validation':list(range(2026120500,2026120520)),
          'final_test':[2026120430,2026120431],'transfer':[],
          'reserved_unseen_seeds':[]}
    monkeypatch.setattr(campaign,'campaign_seed_plan',lambda args:(plan,{'events':[],'exposed_seeds':[]}))
    monkeypatch.setattr(campaign,'campaign_budget',lambda args:(0,{}))
    monkeypatch.setattr(campaign,'core_cost_reservation',lambda seeds:
                        {'episode_upper_seconds':100.,'gpu_seconds_estimate':600.})
    args=SimpleNamespace(arms=['B4'],iterations=1,gpu_hours=8.,wall_hours=8.,
                         max_gpus=1,minimum_free_mib=21000,generalization=False,
                         checkpoint_iterations=None,continue_from=None)
    protocol=campaign.make_protocol(args,tmp_path)
    assert protocol['primary_training_arm']=='B4'
    assert set(protocol['configs'])=={'B0','B1','B4'}
    assert protocol['core_evaluation_labels']==['B0','B1','B4']
    assert protocol['requested_training_arms']==['B4']


@pytest.mark.parametrize("red", ["finite", "aggressive", "stealthy", "impact", "degrade"])
def test_paper_prompt_all_llm_uses_one_backend_and_no_rl_weights(tmp_path, offline, red):
    config = load(Path(__file__).resolve().parents[1] / "research_configs/acd-qwen3-8b.yaml")
    config = validate({**deepcopy(config), "composition": "all_llm", "red": red,
                       "steps": 6, "episodes": 1, "eval_seeds": [2026120400]})
    config["diagnostics"] = {}
    client = TestModel()
    summary = run(config, output=tmp_path / red, client=client)
    assert summary["result_kind"] == "mock_test"
    assert summary["status"] == "completed"
    episode = summary["episodes"][0]
    assert episode["weights"] == {} and len(client.calls) == 25
    rows = [json.loads(line) for line in (tmp_path / red / "episode-0000.jsonl").read_text().splitlines()]
    assert len(rows) == 25 and {r["policy"] for r in rows} == {"llm"}
    assert {r["agent"] for r in rows} == {f"blue_agent_{i}" for i in range(5)}
    for row in rows:
        assert row["policy_invoked"] and row["skill_id"] is None
        assert "COMMON CONTROLLED ACTION RULES" not in row["state"]
        assert "EXECUTABLE ACTION CONTRACT" not in row["user_prompt"]
        assert "OBSERVABLE EPISODE CASE LEDGER" not in row["user_prompt"]
