"""Exercise the deploy entry points with process shims, including an SSH disconnect."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PWSH = os.environ.get("PWSH") or shutil.which("pwsh")


@unittest.skipIf(os.name == "nt", "Uses POSIX executable shims")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name).resolve() / "Checkout with spaces"
        self.deploy = self.repo / "deploy"
        self.log = self.repo / "calls.jsonl"
        self.env = {**os.environ, "COMMAND_LOG": str(self.log)}
        self.deploy.mkdir(parents=True)

    def shim(self, path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def run_command(self, command):
        return subprocess.run(command, cwd=self.repo, env=self.env, timeout=15,
                              capture_output=True, text=True)

    def test_mac_start_uses_local_model_and_disables_hub(self):
        scripts = self.deploy / "macos"
        scripts.mkdir()
        shutil.copy(ROOT / "deploy/macos/start.sh", scripts)
        (self.repo / "server").symlink_to(ROOT / "server", target_is_directory=True)
        self.shim(scripts / ".venv/bin/python", """
import json, os, sys
from sash.config import model_api_key
print(json.dumps([sys.argv[1:], os.environ["HF_HUB_OFFLINE"], model_api_key()]))
""")
        key = self.repo / "token"
        key.write_text("\ufeff \ttest-credential\r\n", encoding="utf-8")
        self.env.pop("MODEL_API_KEY", None)
        self.env.update(MODEL_API_KEY_FILE=str(key), LUMINE_MODEL_PATH="Local weights")
        command = ["bash", "deploy/macos/start.sh", "--port", "8999"]
        result = self.run_command(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        args, offline, api_key = json.loads(result.stdout)
        self.assertEqual(args, ["-P", "-m", "sash.apple_server", "--model-path", "Local weights",
                                "--port", "8999"])
        self.assertEqual((offline, api_key), ("1", "test-credential"))
        for contents in ("\n", " \t\r\n"):
            with self.subTest(contents=contents):
                key.write_text(contents, encoding="utf-8")
                result = self.run_command(command)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("MODEL_API_KEY_FILE is empty", result.stderr)
        key.unlink()
        self.env["MODEL_API_KEY"] = "explicit-test-key"
        result = self.run_command(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)[2], "explicit-test-key")

    @unittest.skipUnless(PWSH, "Requires PowerShell")
    def test_windows_launches_configured_game_or_saved_image(self):
        scripts = self.deploy / "windows"
        scripts.mkdir()
        shutil.copy(ROOT / "deploy/windows/start.ps1", scripts)
        self.shim(self.repo / "client/.venv/Scripts/python.exe", """
import json, sys
print(json.dumps(sys.argv[1:]))
""")
        command = [PWSH, "-NoProfile", "-File", "deploy/windows/start.ps1"]
        result = self.run_command(command + ["-Language", "cn", "-CaptureAfterAction"])
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertEqual(args[args.index("--game") + 1], "genshin_impact_cn")
        self.assertEqual(args[args.index("--max-steps") + 1], "5")
        self.assertEqual(args[args.index("--frame-height") + 1], "720")
        self.assertIn("--no-frame-log", args)
        self.assertIn("--capture-after-action", args)
        fixture = self.repo / "server/tests/test_data/screenshots/room.png"
        fixture.parent.mkdir(parents=True)
        fixture.touch()
        result = self.run_command(command + ["-CheckServer", "-FrameHeight", "360"])
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout)
        self.assertEqual(args[args.index("--check-server") + 1], str(fixture))
        self.assertEqual(args[args.index("--frame-height") + 1], "360")
        self.assertNotIn("--max-steps", args)
        result = self.run_command(command + ["-ServerUrl", "http://192.168.1.40:8000"])
        self.assertNotEqual(result.returncode, 0)

    @unittest.skipUnless(PWSH, "Requires PowerShell")
    def test_tunnel_reconnects_on_same_loopback_port(self):
        ssh = self.repo / "bin/ssh.exe"
        self.shim(ssh, """
import json, os, sys
from pathlib import Path
log = Path(os.environ["COMMAND_LOG"])
retry = log.exists()
with log.open("a") as out:
    out.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(130 if retry else 255)
""")
        second = self.repo / "other-bin/ssh.exe"
        self.shim(second, "raise SystemExit(130)\n")
        self.env["PATH"] = os.pathsep.join((str(ssh.parent), str(second.parent), self.env["PATH"]))
        result = self.run_command([PWSH, "-NoProfile", "-File", str(ROOT / "deploy/windows/tunnel.ps1"),
                                   "-MacHost", "192.168.1.40", "-MacUser", "test",
                                   "-LocalPort", "8800", "-ModelPort", "8001"])
        self.assertIn("Reconnecting in 1 s", result.stdout)
        attempts = list(map(json.loads, self.log.read_text().splitlines()))
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        args = attempts[0]
        self.assertEqual(args[args.index("-L") + 1], "127.0.0.1:8800:127.0.0.1:8001")
        for option in ("BatchMode=yes", "StrictHostKeyChecking=yes", "ExitOnForwardFailure=yes",
                       "ServerAliveInterval=10"):
            self.assertIn(option, args)


if __name__ == "__main__":
    unittest.main()
