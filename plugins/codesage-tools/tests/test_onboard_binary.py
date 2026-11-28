import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "bin" / "codesage-onboard"


class OnboardBinaryTests(unittest.TestCase):
    def test_relative_binary_with_spaces_survives_project_cwd_and_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "different project"
            project.mkdir()
            subprocess.run(["git", "init", "-q", str(project)], check=True)
            binary = root / "tools with spaces" / "codesage"
            binary.parent.mkdir()
            log = root / "calls.jsonl"
            binary.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
with open(os.environ["CALL_LOG"], "a") as stream:
    stream.write(json.dumps(["codesage", os.getcwd(), sys.argv[1:]]) + "\\n")
if sys.argv[1] == "init":
    pathlib.Path(".codesage").mkdir()
    pathlib.Path(".codesage/config.toml").write_text('device = "gpu"\\n')
''')
            binary.chmod(0o755)
            claude = binary.parent / "claude"
            claude.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ["CALL_LOG"], "a") as stream:
    stream.write(json.dumps(["claude", os.getcwd(), sys.argv[1:]]) + "\\n")
''')
            claude.chmod(0o755)
            env = {**os.environ, "PATH": str(binary.parent) + os.pathsep + os.environ["PATH"],
                   "CALL_LOG": str(log)}
            result = subprocess.run(
                ["bash", str(SCRIPT), str(project), "--codesage-bin",
                 "tools with spaces/codesage", "--device", "cpu"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            registration = next(row for row in calls if row[0] == "claude" and row[2][:2] == ["mcp", "add"])
            self.assertEqual(registration[2], ["mcp", "add", "--scope", "user", "codesage", "--", str(binary), "mcp"])
            operations = [row for row in calls if row[0] == "codesage"]
            self.assertTrue(operations)
            self.assertEqual(operations[0][2], ["init"])
            self.assertTrue(all(row[1] == str(project) for row in operations))
            self.assertEqual((project / ".codesage/config.toml").read_text(), 'device = "cpu"\n')
            hint = (project / ".claude/CLAUDE.md").read_text()
            self.assertLess(len(hint.splitlines()), 15)
            project_line = next(line for line in hint.splitlines()
                                if line.startswith("Project argument (JSON string): "))
            self.assertEqual(json.loads(project_line.split(": ", 1)[1]), str(project))

    def _make_stub_env(self, root, *, fail_cmd="", fail_claude=False):
        project = root / "project"
        project.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        tools = root / "tools"
        tools.mkdir()
        binary = tools / "codesage"
        binary.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
sub = sys.argv[1]
if sub == "init":
    pathlib.Path(".codesage").mkdir(exist_ok=True)
    pathlib.Path(".codesage/config.toml").write_text('device = "gpu"\\n')
if sub == os.environ.get("FAIL_CODESAGE_CMD"):
    sys.exit(1)
''')
        binary.chmod(0o755)
        claude = tools / "claude"
        claude.write_text('''#!/usr/bin/env python3
import os, sys
if sys.argv[1:3] == ["mcp", "add"] and os.environ.get("FAIL_CLAUDE_ADD") == "1":
    sys.exit(1)
''')
        claude.chmod(0o755)
        tmpdir = root / "tmp"
        tmpdir.mkdir()
        env = {
            **os.environ,
            "PATH": str(tools) + os.pathsep + os.environ["PATH"],
            "TMPDIR": str(tmpdir),
            "FAIL_CODESAGE_CMD": fail_cmd,
            "FAIL_CLAUDE_ADD": "1" if fail_claude else "0",
        }
        return project, binary, tmpdir, env

    def test_coreml_device_accepted_and_invalid_device_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, binary, tmpdir, env = self._make_stub_env(root)
            result = subprocess.run(
                ["bash", str(SCRIPT), str(project), "--codesage-bin", str(binary), "--device", "coreml"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((project / ".codesage/config.toml").read_text(), 'device = "coreml"\n')
            self.assertEqual(list(tmpdir.iterdir()), [], "temp files leaked in TMPDIR")

            bad = subprocess.run(
                ["bash", str(SCRIPT), str(project), "--codesage-bin", str(binary), "--device", "metal"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("coreml", bad.stderr)

    def test_step_failures_exit_nonzero_without_claiming_done(self):
        cases = (
            ("claude-mcp-add", {"fail_claude": True}, "claude mcp add"),
            ("git-index", {"fail_cmd": "git-index"}, "codesage git-index"),
            ("doctor", {"fail_cmd": "doctor"}, "codesage doctor"),
        )
        for label, kwargs, expected in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                project, binary, tmpdir, env = self._make_stub_env(root, **kwargs)
                result = subprocess.run(
                    ["bash", str(SCRIPT), str(project), "--codesage-bin", str(binary), "--device", "cpu"],
                    cwd=root, env=env, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertNotIn("==> done.", result.stdout)
                self.assertIn(expected, result.stderr)
                self.assertEqual(list(tmpdir.iterdir()), [], "temp files leaked on failure")

    def test_agents_hint_mode_cleans_up_all_temp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, binary, tmpdir, env = self._make_stub_env(root)
            (project / ".gitignore").write_text("AGENTS.md\n")
            (project / "AGENTS.md").write_text("Existing notes\n")
            result = subprocess.run(
                ["bash", str(SCRIPT), str(project), "--codesage-bin", str(binary), "--device", "cpu"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(list(tmpdir.iterdir()), [], "index_log or hint_tmp leaked in TMPDIR")
            self.assertEqual(list(project.glob(".codesage-hint.*")), [], "hint_new leaked in project")


if __name__ == "__main__":
    unittest.main()
