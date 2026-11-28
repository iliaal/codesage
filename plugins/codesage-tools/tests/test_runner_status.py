import os
from pathlib import Path
import subprocess
import tempfile
import unittest


BIN = Path(__file__).resolve().parents[1] / "bin"
METRICS = ("<!-- METRICS: cases=2 miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 "
           "placebo_r10=0.2 rg_r10=0.3 rg_matched_r10=0.4 -->")


class RunnerStatusTests(unittest.TestCase):
    def run_case(self, command, save, status):
        with tempfile.TemporaryDirectory(prefix="runner status ") as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            corpus = root / "corpora"
            corpus.mkdir()
            source = corpus / "project-session-eval.yaml"
            source.write_text("existing corpus\n")
            runner = root / "runner"
            runner.write_text(f"#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$0.args\"\nprintf '%s\\n' '{METRICS}'\nprintf 'runner detail\\n' >&2\nexit {status}\n")
            runner.chmod(0o755)
            args = ["bash", str(BIN / command)]
            if command == "codesage-eval":
                args += [str(project), "--no-extract"]
            args += ["--corpus-dir", str(corpus), "--runner", str(runner)]
            if not save:
                args.append("--no-save")
            result = subprocess.run(args, env={**os.environ, "HOME": str(root / "home")},
                                    capture_output=True, text=True)
            output = result.stdout + result.stderr
            arguments = runner.with_suffix(".args").read_text().splitlines()
            self.assertIn("--auto-reranker-artifacts", arguments)
            if command == "codesage-bench":
                self.assertEqual("--results-json" in arguments, save)
            self.assertEqual(result.returncode, 1 if status else 0, output)
            if status:
                diagnostic = (f"RUNNER FAILED rc={status}" if command == "codesage-bench"
                              else f"bench runner failed (rc={status})")
                self.assertIn(diagnostic, output)
                self.assertNotIn("miss_rate=0.0", result.stdout)
                self.assertNotIn("effectiveness summary", result.stdout)
            else:
                self.assertNotIn("FAILED", output)
                self.assertNotIn("runner failed", output)
                self.assertIn("miss_rate", result.stdout)
                if command == "codesage-bench":
                    self.assertIn("cases=2  miss_rate=0.0  median_first=1  r@5=1.0  r@10=1.0\n", result.stdout)
                else:
                    self.assertIn("    recall@5:     1.0\n", result.stdout)
                    self.assertIn("    recall@10:    1.0\n", result.stdout)
                self.assertNotIn("0.2", result.stdout)
                self.assertNotIn("0.3", result.stdout)
                self.assertNotIn("0.4", result.stdout)
            history = list((corpus / "history").glob("*.md"))
            self.assertEqual(len(history), int(save))
            if save:
                self.assertEqual(history[0].read_text(), METRICS + "\nrunner detail\n")
            self.assertEqual(source.read_text(), "existing corpus\n")

    def test_missing_metrics_line_fails_in_both_commands(self):
        for command in ("codesage-bench", "codesage-eval"):
            for save in (False, True):
                with self.subTest(command=command, save=save), \
                        tempfile.TemporaryDirectory(prefix="runner missing metrics ") as directory:
                    root = Path(directory)
                    project = root / "project"
                    project.mkdir()
                    corpus = root / "corpora"
                    corpus.mkdir()
                    (corpus / "project-session-eval.yaml").write_text("existing corpus\n")
                    runner = root / "runner"
                    runner.write_text("#!/bin/bash\nprintf 'no metrics here\\n'\nexit 0\n")
                    runner.chmod(0o755)
                    args = ["bash", str(BIN / command)]
                    if command == "codesage-eval":
                        args += [str(project), "--no-extract"]
                    args += ["--corpus-dir", str(corpus), "--runner", str(runner)]
                    if not save:
                        args.append("--no-save")
                    result = subprocess.run(args, env={**os.environ, "HOME": str(root / "home")},
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("METRICS", result.stdout + result.stderr)

    def test_project_name_with_metric_tokens_does_not_corrupt_summary(self):
        real_format = (
            "<!-- METRICS: miss_rate=0.0000 median_first=1 r5=1.0000 r10=1.0000 cases=2 "
            "project=demo r10=0.7 cases=99 miss_rate=0.9 head=abc model=m reranker=none "
            "baseline=base r10=0.8 run_at=2026-01-01T00:00:00Z codesage=0.56.0 "
            "search_failures=0 placebo_r10=0.2 rg_r10=0.3 rg_matched_r10=0.4 -->"
        )
        for command in ("codesage-bench", "codesage-eval"):
            with self.subTest(command=command), \
                    tempfile.TemporaryDirectory(prefix="runner metric collision ") as directory:
                root = Path(directory)
                project = root / "demo r10=0.7"
                project.mkdir()
                corpus = root / "corpora"
                corpus.mkdir()
                (corpus / "demo r10=0.7-session-eval.yaml").write_text("existing corpus\n")
                runner = root / "runner"
                runner.write_text(f"#!/bin/bash\nprintf '%s\\n' '{real_format}'\nexit 0\n")
                runner.chmod(0o755)
                args = ["bash", str(BIN / command)]
                if command == "codesage-eval":
                    args += [str(project), "--no-extract"]
                args += ["--corpus-dir", str(corpus), "--runner", str(runner), "--no-save"]
                result = subprocess.run(args, env={**os.environ, "HOME": str(root / "home")},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if command == "codesage-bench":
                    lines = result.stdout.splitlines()
                    cases_line = next(line for line in lines if line.startswith("    cases="))
                    summary_row = next(line for line in lines if line.startswith("demo r10=0.7-session-eval"))
                    self.assertEqual(
                        cases_line,
                        "    cases=2  miss_rate=0.0000  median_first=1  r@5=1.0000  r@10=1.0000",
                    )
                    self.assertEqual(summary_row.split()[-5:], ["2", "0.0000", "1", "1.0000", "1.0000"])
                    metric_section = cases_line + "\n" + " ".join(summary_row.split()[-5:])
                    self.assertNotIn("0.7", metric_section)
                else:
                    metric_lines = [
                        line for line in result.stdout.splitlines()
                        if line.startswith(("    cases mined:", "    miss_rate:",
                                            "    median_first:", "    recall@5:", "    recall@10:"))
                    ]
                    metric_section = "\n".join(metric_lines)
                    self.assertEqual(metric_lines, [
                        "    cases mined:  2",
                        "    miss_rate:    0.0000",
                        "    median_first: 1",
                        "    recall@5:     1.0000",
                        "    recall@10:    1.0000",
                    ])
                for forbidden in ("0.8", "99", "0.2", "0.3", "0.4"):
                    self.assertNotIn(forbidden, metric_section)

    def test_inline_marker_ignored_and_duplicate_or_nonnumeric_metrics_fail(self):
        genuine = (
            "<!-- METRICS: miss_rate=0.0000 median_first=2.5 r5=0.5000 r10=1.0000 cases=2 "
            "project=demo head=abc model=m reranker=none baseline=b run_at=t codesage=0.56.0 -->"
        )
        inline_decoy = (
            "| case | <!-- METRICS: cases=99 miss_rate=0.9 median_first=9 r5=0.1 r10=0.1 --> |"
        )
        for command in ("codesage-bench", "codesage-eval"):
            with self.subTest(command=command, case="inline-decoy"), \
                    tempfile.TemporaryDirectory(prefix="runner inline ") as directory:
                root = Path(directory)
                project = root / "project"
                project.mkdir()
                corpus = root / "corpora"
                corpus.mkdir()
                (corpus / "project-session-eval.yaml").write_text("existing corpus\n")
                runner = root / "runner"
                runner.write_text(
                    f"#!/bin/bash\nprintf '%s\\n%s\\n' '{inline_decoy}' '{genuine}'\nexit 0\n"
                )
                runner.chmod(0o755)
                args = ["bash", str(BIN / command)]
                if command == "codesage-eval":
                    args += [str(project), "--no-extract"]
                args += ["--corpus-dir", str(corpus), "--runner", str(runner), "--no-save"]
                result = subprocess.run(args, env={**os.environ, "HOME": str(root / "home")},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if command == "codesage-bench":
                    self.assertIn(
                        "    cases=2  miss_rate=0.0000  median_first=2.5  r@5=0.5000  r@10=1.0000\n",
                        result.stdout,
                    )
                else:
                    self.assertIn("    cases mined:  2\n", result.stdout)
                    self.assertIn("    median_first: 2.5\n", result.stdout)
                    self.assertIn("    recall@10:    1.0000\n", result.stdout)

            bad_outputs = (
                ("duplicate-standalone", f"{genuine}\n{genuine}"),
                ("inline-only", inline_decoy),
                ("cases-zero", "<!-- METRICS: cases=0 miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 -->"),
                ("cases-alpha", "<!-- METRICS: cases=two miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 -->"),
                ("miss-nan", "<!-- METRICS: cases=2 miss_rate=NaN median_first=1 r5=1.0 r10=1.0 -->"),
                ("median-zero", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=0 r5=1.0 r10=1.0 -->"),
                ("median-bad", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=bad r5=1.0 r10=1.0 -->"),
                ("r5-inf", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=1 r5=inf r10=1.0 -->"),
                ("r10-bad", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=1 r5=1.0 r10=foo -->"),
                ("dup-key", "<!-- METRICS: cases=2 cases=3 miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 -->"),
                ("dup-empty-cases", "<!-- METRICS: cases= cases=2 miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 -->"),
                ("dup-empty-miss-rate", "<!-- METRICS: cases=2 miss_rate= miss_rate=0.0 median_first=1 r5=1.0 r10=1.0 -->"),
                ("dup-empty-median-first", "<!-- METRICS: cases=2 miss_rate=0.0 median_first= median_first=1 r5=1.0 r10=1.0 -->"),
                ("dup-empty-r5", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=1 r5= r5=1.0 r10=1.0 -->"),
                ("dup-empty-r10", "<!-- METRICS: cases=2 miss_rate=0.0 median_first=1 r5=1.0 r10= r10=1.0 -->"),
            )
            for label, payload in bad_outputs:
                with self.subTest(command=command, case=label), \
                        tempfile.TemporaryDirectory(prefix="runner invalid ") as directory:
                    root = Path(directory)
                    project = root / "project"
                    project.mkdir()
                    corpus = root / "corpora"
                    corpus.mkdir()
                    (corpus / "project-session-eval.yaml").write_text("existing corpus\n")
                    runner = root / "runner"
                    runner.write_text(f"#!/bin/bash\nprintf '%s\\n' '{payload}'\nexit 0\n")
                    runner.chmod(0o755)
                    args = ["bash", str(BIN / command)]
                    if command == "codesage-eval":
                        args += [str(project), "--no-extract"]
                    args += ["--corpus-dir", str(corpus), "--runner", str(runner), "--no-save"]
                    result = subprocess.run(args, env={**os.environ, "HOME": str(root / "home")},
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_failure_status_in_both_commands_and_history_modes(self):
        for command in ("codesage-bench", "codesage-eval"):
            for save in (False, True):
                for status in (7, 42, 143):
                    with self.subTest(command=command, save=save, status=status):
                        self.run_case(command, save, status)

    def test_success_in_both_commands_and_history_modes(self):
        for command in ("codesage-bench", "codesage-eval"):
            for save in (False, True):
                with self.subTest(command=command, save=save):
                    self.run_case(command, save, 0)


if __name__ == "__main__":
    unittest.main()
