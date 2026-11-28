"""File-ranked NDCG counts each annotated file once, regardless of spans."""

import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "bench" / "semble-ndcg-runner"


class NdcgTargetTests(unittest.TestCase):
    def score(self, relevant, secondary, returned, limit=10):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "corpus" / "fixture"
            (repo / ".codesage").mkdir(parents=True)
            with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "fixture.json").write_text(json.dumps([
                {"query": "fixture query", "relevant": relevant, "secondary": secondary}
            ]))
            repos = root / "repos.json"
            repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
            binary = root / "codesage-fixture"
            binary.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                "if sys.argv[1:3] == ['status', '--json']:\n"
                "    print(json.dumps({'semantic': {'state': 'fresh'}, 'drift': {'kind': 'fresh', 'indexed_files_behind': 0, 'indexed_files_behind_bounded': False}})); sys.exit(0)\n"
                f"paths = {returned!r}\n"
                "print(json.dumps({'results': [{'file_path': p} for p in paths]}))\n"
            )
            binary.chmod(0o755)
            artifact = root / "score.json"
            proc = subprocess.run([
                sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                "--annotations", str(annotations), "--repos", str(repos),
                "--codesage-bin", str(binary), "--json", str(artifact),
                "--limit", str(limit),
            ], capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report, json.loads(artifact.read_text()))
            return report, proc.stderr

    def assert_score(self, relevant, secondary, returned, expected, limit=10):
        report, stderr = self.score(relevant, secondary, returned, limit)
        metric = f"ndcg@{limit}"
        repo = report["per_repo"]["fixture"]
        query = repo["query_results"][0]
        self.assertEqual(query["status"], "ok")
        self.assertAlmostEqual(query[metric], expected)
        self.assertEqual(repo[metric], round(expected, 4))
        self.assertEqual(report["by_language"]["rust"][metric], round(expected, 4))
        self.assertIn(f"{metric}={expected:.3f}", stderr)
        self.assertEqual(repo["queries"], 1)
        self.assertEqual(report["warnings"], [])

    def test_duplicate_annotations_do_not_lower_a_perfect_file_hit(self):
        cases = [
            (["src/gold.rs", "src/gold.rs"], []),
            (["src/gold.rs:1-5", {"path": "src/gold.rs:9-12"}], []),
            ([{"path": "src/gold.rs:1-5"}], ["src/gold.rs:9-12"]),
            ([], ["src/gold.rs", {"path": "src/gold.rs"}]),
            (["src\\gold.rs"], ["src/gold.rs"]),
        ]
        for relevant, secondary in cases:
            with self.subTest(relevant=relevant, secondary=secondary):
                self.assert_score(relevant, secondary, ["src/gold.rs"], 1.0)

    def test_duplicates_do_not_change_partial_or_cutoff_scores(self):
        ideal = 1 + 1 / math.log2(3)
        for limit in (1, 2, 3):
            with self.subTest(limit=limit):
                # The repeated found file must not outweigh a distinct missing file.
                score = 0.0 if limit == 1 else (1 / math.log2(3)) / ideal
                self.assert_score(
                    ["src/gold.rs:1-5", "src/missing.rs"],
                    [{"path": "src/gold.rs:9-12"}],
                    ["noise.rs", "src/gold.rs"], score, limit,
                )

    def test_distinct_targets_and_result_deduplication_are_unchanged(self):
        cases = [
            (["src/gold.rs"], [], ["src/gold.rs"], 1.0, 10),
            (["src/gold.rs"], ["src/other.rs"],
             ["src/gold.rs", "src/gold.rs", "src/other.rs"], 1.0, 2),
            (["src/gold.rs"], ["src/other.rs"], ["src/gold.rs"],
             1 / (1 + 1 / math.log2(3)), 10),
            (["src/gold.rs"], ["other/gold.rs"], ["src/gold.rs"],
             1 / (1 + 1 / math.log2(3)), 10),
            (["src/gold.rs"], [], ["noise.rs"], 0.0, 10),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assert_score(*case)

    def test_crashed_and_empty_target_queries_excluded_from_means_and_exit_3(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "corpus" / "fixture"
            (repo / ".codesage").mkdir(parents=True)
            with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "fixture.json").write_text(json.dumps([
                {"query": "ok-query", "relevant": ["src/gold.rs"], "secondary": []},
                {"query": "crash-query", "relevant": ["src/gold.rs"], "secondary": []},
                {"query": "empty-target-query", "relevant": [], "secondary": []},
            ]))
            repos = root / "repos.json"
            repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
            binary = root / "codesage-fixture"
            binary.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                "if sys.argv[1:3] == ['status', '--json']:\n"
                "    print(json.dumps({'semantic': {'state': 'fresh'}, 'drift': {'kind': 'fresh', 'indexed_files_behind': 0, 'indexed_files_behind_bounded': False}})); sys.exit(0)\n"
                "if sys.argv[-1] == 'crash-query':\n"
                "    sys.exit(2)\n"
                "print(json.dumps({'results': [{'file_path': 'src/gold.rs'}]}))\n"
            )
            binary.chmod(0o755)
            base_cmd = [
                sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                "--annotations", str(annotations), "--repos", str(repos),
                "--codesage-bin", str(binary),
            ]
            proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            report = json.loads(proc.stdout)
            repo_row = report["per_repo"]["fixture"]
            self.assertEqual(repo_row["ndcg@10"], 1.0)
            self.assertEqual(report["by_language"]["rust"]["ndcg@10"], 1.0)
            self.assertEqual(repo_row["queries"], 3)
            self.assertEqual(repo_row["scored_queries"], 1)
            self.assertEqual(repo_row["unscored_queries"], 2)
            self.assertEqual(repo_row["degraded"], {"crashed": 1, "empty-targets": 1})
            self.assertEqual([r["ndcg@10"] for r in repo_row["query_results"]], [1.0, None, None])

            allowed = subprocess.run([*base_cmd, "--allow-degraded"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_stale_semantic_index_skips_repo_and_exits_3(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "corpus" / "fixture"
            (repo / ".codesage").mkdir(parents=True)
            with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "fixture.json").write_text(json.dumps([
                {"query": "q", "relevant": ["src/gold.rs"], "secondary": []},
            ]))
            repos = root / "repos.json"
            repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
            binary = root / "codesage-fixture"
            binary.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                "if sys.argv[1:3] == ['status', '--json']:\n"
                "    print(json.dumps({'semantic': {'state': 'stale'}})); sys.exit(0)\n"
                "sys.exit('search should not run on stale repo')\n"
            )
            binary.chmod(0o755)
            base_cmd = [
                sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                "--annotations", str(annotations), "--repos", str(repos),
                "--codesage-bin", str(binary),
            ]
            proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["per_repo"], {})
            self.assertEqual(len(report["skipped"]), 1)
            self.assertIn("stale", report["skipped"][0])

            allowed = subprocess.run([*base_cmd, "--allow-degraded"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_checkout_drift_skips_repo_even_when_semantic_state_is_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "corpus" / "fixture"
            (repo / ".codesage").mkdir(parents=True)
            with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "fixture.json").write_text(json.dumps([
                {"query": "q", "relevant": ["src/gold.rs"], "secondary": []},
            ]))
            repos = root / "repos.json"
            repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
            binary = root / "codesage-fixture"
            binary.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                "if sys.argv[1:3] == ['status', '--json']:\n"
                "    print(json.dumps({\n"
                "        'semantic': {'state': 'fresh'},\n"
                "        'drift': {'kind': 'behind_head', 'indexed_files_behind': 2, 'indexed_files_behind_bounded': False},\n"
                "    })); sys.exit(0)\n"
                "sys.exit('search should not run on drifted repo')\n"
            )
            binary.chmod(0o755)
            base_cmd = [
                sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                "--annotations", str(annotations), "--repos", str(repos),
                "--codesage-bin", str(binary),
            ]
            proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["per_repo"], {})
            self.assertEqual(len(report["skipped"]), 1)
            self.assertIn("indexed_files_behind=2", report["skipped"][0])

            allowed = subprocess.run([*base_cmd, "--allow-degraded"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_unmeasured_checkout_drift_skips_repo_while_unbounded_zero_scores(self):
        cases = (
            ("missing-drift", {"semantic": {"state": "fresh"}}, False),
            ("null-drift", {"semantic": {"state": "fresh"}, "drift": None}, False),
            ("invalid-drift-type", {"semantic": {"state": "fresh"}, "drift": "fresh"}, False),
            ("omitted-bounded", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0}}, False),
            ("bounded-int-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0, "indexed_files_behind_bounded": 0}}, False),
            ("bounded-str-false", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0, "indexed_files_behind_bounded": "false"}}, False),
            ("bounded-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0, "indexed_files_behind_bounded": None}}, False),
            ("fresh-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0, "indexed_files_behind_bounded": False}}, True),
            ("fresh-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, True),
            ("fresh-bounded", {"semantic": {"state": "fresh"}, "drift": {"kind": "fresh", "indexed_files_behind": 0, "indexed_files_behind_bounded": True}}, False),
            ("not-git-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "not_git", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, True),
            ("not-git-bounded", {"semantic": {"state": "fresh"}, "drift": {"kind": "not_git", "indexed_files_behind": None, "indexed_files_behind_bounded": True}}, False),
            ("behind-unbounded-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "behind_head", "indexed_files_behind": 0, "indexed_files_behind_bounded": False}}, True),
            ("behind-bounded-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "behind_head", "indexed_files_behind": 0, "indexed_files_behind_bounded": True}}, False),
            ("behind-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "behind_head", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, False),
            ("unrelated-unbounded-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "unrelated_ancestor", "indexed_files_behind": 0, "indexed_files_behind_bounded": False}}, True),
            ("unrelated-bounded-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "unrelated_ancestor", "indexed_files_behind": 0, "indexed_files_behind_bounded": True}}, False),
            ("unrelated-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "unrelated_ancestor", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, False),
            ("unrelated-nonzero", {"semantic": {"state": "fresh"}, "drift": {"kind": "unrelated_ancestor", "indexed_files_behind": 1, "indexed_files_behind_bounded": False}}, False),
            ("never-indexed-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "never_indexed", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, False),
            ("never-indexed-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "never_indexed", "indexed_files_behind": 0, "indexed_files_behind_bounded": False}}, False),
            ("unknown-null", {"semantic": {"state": "fresh"}, "drift": {"kind": "unknown", "indexed_files_behind": None, "indexed_files_behind_bounded": False}}, False),
            ("unknown-zero", {"semantic": {"state": "fresh"}, "drift": {"kind": "unknown", "indexed_files_behind": 0, "indexed_files_behind_bounded": False}}, False),
        )
        for label, status_payload, should_score in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                repo = root / "corpus" / "fixture"
                (repo / ".codesage").mkdir(parents=True)
                with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                    con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                    con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
                annotations = root / "annotations"
                annotations.mkdir()
                (annotations / "fixture.json").write_text(json.dumps([
                    {"query": "q", "relevant": ["src/gold.rs"], "secondary": []},
                ]))
                repos = root / "repos.json"
                repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
                binary = root / "codesage-fixture"
                binary.write_text(
                    f"#!{sys.executable}\nimport json, sys\n"
                    "if '--version' in sys.argv:\n"
                    "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                    "if sys.argv[1:3] == ['status', '--json']:\n"
                    f"    print(json.dumps({status_payload!r})); sys.exit(0)\n"
                    "print(json.dumps({'results': [{'file_path': 'src/gold.rs'}]}))\n"
                )
                binary.chmod(0o755)
                base_cmd = [
                    sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                    "--annotations", str(annotations), "--repos", str(repos),
                    "--codesage-bin", str(binary),
                ]
                proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=20)
                report = json.loads(proc.stdout)
                if should_score:
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(report["skipped"], [])
                    self.assertEqual(report["per_repo"]["fixture"]["ndcg@10"], 1.0)
                else:
                    self.assertEqual(proc.returncode, 3, proc.stderr)
                    self.assertEqual(report["per_repo"], {})
                    self.assertEqual(len(report["skipped"]), 1)
                    if label in ("missing-drift", "omitted-bounded", "unknown-null"):
                        allowed = subprocess.run([*base_cmd, "--allow-degraded"],
                                                 capture_output=True, text=True, timeout=20)
                        self.assertEqual(allowed.returncode, 0, allowed.stderr)

    def test_lexical_fallback_reason_degrades_run_while_retaining_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "corpus" / "fixture"
            (repo / ".codesage").mkdir(parents=True)
            with sqlite3.connect(repo / ".codesage" / "index.db") as con:
                con.execute("CREATE TABLE semantic_files (file_path TEXT)")
                con.execute("INSERT INTO semantic_files VALUES ('src/gold.rs')")
            annotations = root / "annotations"
            annotations.mkdir()
            (annotations / "fixture.json").write_text(json.dumps([
                {"query": "AbsentNeedle", "relevant": ["src/gold.rs"], "secondary": []},
            ]))
            repos = root / "repos.json"
            repos.write_text(json.dumps([{"name": "fixture", "language": "rust"}]))
            binary = root / "codesage-fixture"
            binary.write_text(
                f"#!{sys.executable}\nimport json, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('codesage 0.0.0 (fixture)'); sys.exit(0)\n"
                "if sys.argv[1:3] == ['status', '--json']:\n"
                "    print(json.dumps({'semantic': {'state': 'fresh'}, 'drift': {'kind': 'fresh', 'indexed_files_behind': 0, 'indexed_files_behind_bounded': False}})); sys.exit(0)\n"
                "print(json.dumps({\n"
                "    'results': [{'file_path': 'src/gold.rs'}],\n"
                "    'lexical_fallback_reason': 'Lexical lookup failed; retained dense candidates: no such table',\n"
                "}))\n"
            )
            binary.chmod(0o755)
            base_cmd = [
                sys.executable, str(SCRIPT), "--corpus", str(root / "corpus"),
                "--annotations", str(annotations), "--repos", str(repos),
                "--codesage-bin", str(binary),
            ]
            proc = subprocess.run(base_cmd, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 3, proc.stderr)
            report = json.loads(proc.stdout)
            repo_row = report["per_repo"]["fixture"]
            self.assertEqual(repo_row["ndcg@10"], 1.0)
            self.assertEqual(report["by_language"]["rust"]["ndcg@10"], 1.0)
            self.assertEqual(repo_row["degraded"], {"degraded": 1})
            row = repo_row["query_results"][0]
            self.assertEqual(row["status"], "degraded")
            self.assertEqual(row["quality_degradation"], ["lexical-fallback"])
            self.assertIn("no such table", row["lexical_fallback_reason"])
            self.assertEqual(report["warnings"], ["fixture: 1 query(s) degraded"])

            allowed = subprocess.run([*base_cmd, "--allow-degraded"],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)


if __name__ == "__main__":
    unittest.main()
