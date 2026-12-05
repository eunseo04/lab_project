"""Check result integrity and append behaviour without loading a model."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_acd


class ResultRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "completed"
        self.output.mkdir()
        # Original hybrid/finite returns from the completed API-path evaluation.
        self.summary = {
            "parameters": {"seed": 42069, "episode_length": 500, "max_episodes": 2},
            "reward": {"mean": -539, "stdev": 84.8528137423857},
            "time": {"start": "2026-12-04 17:35:15.628479",
                     "end": "2026-12-04 18:39:34.483435", "elapsed": "1:04:18.854956"},
        }
        self.write_summary()
        (self.output / "full.txt").write_text(
            "CybORG v4.0, Scenario4\nactions: [],\n observations: [],\n total reward: -479\n"
            "actions: [],\n observations: [],\n total reward: -599\n"
        )
        self.metadata = {"team": "hybrid", "red_agent": "FiniteStateRedAgent",
                         "backend": "openai-local-transformers", "model_name": "Qwen/Qwen3-8B"}
        self.csv = self.root / "performance.csv"

    def write_summary(self):
        (self.output / "summary.json").write_text(json.dumps(self.summary))

    def rows(self):
        return run_acd.result_rows(self.output, self.metadata)

    def read_csv(self):
        with self.csv.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_episode_scores_and_idempotent_registration(self):
        self.assertEqual(run_acd.append_csv(self.csv, self.rows()), 2)
        original = self.csv.read_bytes()
        self.assertEqual(run_acd.append_csv(self.csv, self.rows()), 0)
        self.assertEqual(self.csv.read_bytes(), original)
        rows = self.read_csv()
        self.assertEqual([float(row["joint_return"]) for row in rows], [-479, -599])
        self.assertEqual({row["backend"] for row in rows}, {"openai-local-transformers"})
        self.assertEqual(rows[0]["simulator_steps"], "")  # No invented actual step count.
        self.assertAlmostEqual(float(rows[0]["evaluation_seconds"]), 3858.854956)

    def test_mismatching_aggregate_is_rejected_before_append(self):
        run_acd.append_csv(self.csv, [])
        for key, value in (("mean", -1), ("stdev", 0), ("mean", float("nan"))):
            with self.subTest(key=key, value=value):
                old = self.summary["reward"][key]
                self.summary["reward"][key] = value
                self.write_summary()
                with self.assertRaises(ValueError):
                    run_acd.append_csv(self.csv, self.rows())
                self.assertEqual(self.read_csv(), [])
                self.summary["reward"][key] = old

    def test_missing_episode_and_nonfinite_return_are_rejected(self):
        for text in ("total reward: -479\n", "total reward: nan\ntotal reward: -599\n"):
            with self.subTest(text=text):
                (self.output / "full.txt").write_text(text)
                with self.assertRaises(ValueError):
                    self.rows()

    def test_failed_runs_are_excluded(self):
        (self.output / "execution.json").write_text(json.dumps({"status": "failed"}))
        with self.assertRaises(ValueError):
            self.rows()

    def test_wrong_historical_team_is_rejected(self):
        (self.output / "execution.json").write_text(json.dumps(
            {"status": "completed", "team": "all_llm", "red": "FiniteStateRedAgent"}))
        with self.assertRaises(ValueError):
            self.rows()

    def test_conflicting_backend_cannot_relabel_existing_scores(self):
        run_acd.append_csv(self.csv, self.rows())
        original = self.csv.read_bytes()
        self.metadata["backend"] = "huggingface"
        with self.assertRaises(ValueError):
            run_acd.append_csv(self.csv, self.rows())
        self.assertEqual(self.csv.read_bytes(), original)

    def test_record_command_rejects_overriding_a_native_manifest(self):
        (self.output / "measurement.json").write_text(json.dumps(self.metadata))
        result = subprocess.run(
            [sys.executable, "-B", str(run_acd.PROJECT / "run_acd.py"), "record", str(self.output),
             "--backend", "huggingface", "--csv", str(self.csv)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("measurement.json", result.stderr)
        self.assertFalse(self.csv.exists())

    def test_concurrent_record_commands_do_not_duplicate_rows_or_headers(self):
        command = [sys.executable, "-B", str(run_acd.PROJECT / "run_acd.py"),
                   "record", str(self.output), "--csv", str(self.csv),
                   "--team", "hybrid", "--red", "FiniteStateRedAgent",
                   "--backend", "openai-local-transformers", "--model-name", "Qwen/Qwen3-8B"]
        workers = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(4)]
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=20)
            self.assertEqual(worker.returncode, 0, (stdout, stderr))
        self.assertEqual(len(self.read_csv()), 2)
        self.assertEqual(self.csv.read_text().count(",episode_index,"), 1)

    def test_incompatible_csv_is_preserved(self):
        self.csv.write_text("different,columns\n1,2\n")
        with self.assertRaises(ValueError):
            run_acd.append_csv(self.csv, self.rows())
        self.assertEqual(self.csv.read_text(), "different,columns\n1,2\n")

    def test_callback_detects_double_steps(self):
        records = [{"event": "reset", "episode": 0, "simulator_step": 0, "unix_time": 1},
                   {"event": "step", "episode": 0, "simulator_step": 2, "unix_time": 2}]
        (self.output / "callback.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        with self.assertRaises(ValueError):
            self.rows()

    def test_elapsed_time_over_one_day(self):
        for text, seconds in (("1 day, 2:03:04.5", 93784.5), ("2 days, 2:03:04.5", 180184.5)):
            with self.subTest(text=text):
                self.summary["time"]["elapsed"] = text
                self.write_summary()
                self.assertEqual(self.rows()[0]["evaluation_seconds"], seconds)


if __name__ == "__main__":
    unittest.main()
