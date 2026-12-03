"""Check the deployment scripts with native OpenSSH on a disposable Windows runner."""

import ast
import asyncio
from contextlib import AsyncExitStack, ExitStack, contextmanager
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
from urllib.parse import urlsplit

import asyncssh
import ntsecuritycon
import win32api
import win32security
from PIL import Image

from support import ColorModel, ROOT, fixture_app, serve

LOOPBACK = "127.0.0.1"
POWERSHELL = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]


@contextmanager
def ssh_config(directory, port, host_key, client_key):
    # Native OpenSSH locates the user's profile through Windows. Never overwrite
    # an existing config or use a real key, agent or known-hosts database.
    identity = directory / "identity"
    identity.touch(exist_ok=False)
    user_sid, _, _ = win32security.LookupAccountName(None, win32api.GetUserName())
    acl = win32security.ACL()
    acl.AddAccessAllowedAce(win32security.ACL_REVISION, ntsecuritycon.FILE_ALL_ACCESS, user_sid)
    flags = win32security.DACL_SECURITY_INFORMATION | win32security.PROTECTED_DACL_SECURITY_INFORMATION
    win32security.SetNamedSecurityInfo(str(identity), win32security.SE_FILE_OBJECT, flags, None, None, acl, None)
    client_key.write_private_key(identity)
    hosts = directory / "known_hosts"
    hosts.write_bytes(f"[{LOOPBACK}]:{port} ".encode() + host_key.export_public_key())
    config = Path.home() / ".ssh" / "config"
    with ExitStack() as cleanup:
        if not config.parent.exists():
            config.parent.mkdir()
            cleanup.callback(config.parent.rmdir)
        with config.open("x", encoding="utf-8") as stream:
            cleanup.callback(config.unlink)
            stream.write(f'Host lumine-tunnel-fixture\n  HostName {LOOPBACK}\n'
                         f'  IdentityFile "{identity.as_posix()}"\n  IdentitiesOnly yes\n'
                         f'  UserKnownHostsFile "{hosts.as_posix()}"\n  GlobalKnownHostsFile none\n'
                         '  IdentityAgent none\n  UpdateHostKeys no\n')
        yield


async def wait_listener(port, *, listening):
    async with asyncio.timeout(25):
        while True:
            try:
                _, writer = await asyncio.open_connection(LOOPBACK, port)
            except ConnectionRefusedError:
                if not listening:
                    return
            else:
                writer.close()
                await writer.wait_closed()
                if listening:
                    return
            await asyncio.sleep(0.05)


def probe(directory, local_port, token, color, expected_key):
    scene = directory / f"{color}.png"
    Image.new("RGB", (160, 90), color).save(scene)
    result = subprocess.run([
        *POWERSHELL, ROOT / "deploy/windows/start.ps1", "-CheckServer", "-Screenshot", scene,
        "-ServerUrl", f"http://{LOOPBACK}:{local_port}",
    ], cwd=directory, env={**os.environ, "MODEL_API_KEY": token}, capture_output=True,
       encoding="utf-8", timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Received 6 action slices" in result.stdout and "Game input disabled." in result.stdout
    assert ast.literal_eval(result.stdout.splitlines()[-1]) == [((0, 0, 0), [expected_key])] * 6
    print(f"{color} saved image accepted six {expected_key.upper()} slices through port {local_port}", flush=True)


async def verify(directory, model_port, token):
    host_key = asyncssh.generate_private_key("ssh-ed25519")
    client_key = asyncssh.generate_private_key("ssh-ed25519")
    connections = []

    class Forwarder(asyncssh.SSHServer):
        def connection_made(self, conn):
            self.conn = conn

        def auth_completed(self):
            connections.append(self.conn)

        def public_key_auth_supported(self):
            return True

        def validate_public_key(self, username, key):
            return username == "fixture" and key.public_data == client_key.public_data

        def connection_requested(self, dest_host, dest_port, orig_host, orig_port):
            return (dest_host, dest_port) == (LOOPBACK, model_port)

    def listen(port):
        return asyncssh.listen(LOOPBACK, port, server_factory=Forwarder, config=None, server_host_keys=[host_key])

    openssh = Path(os.environ["SystemRoot"]) / "System32/OpenSSH"
    version = subprocess.check_output([openssh / "ssh.exe", "-V"], stderr=subprocess.STDOUT, text=True)
    assert "OpenSSH_for_Windows" in version, version
    print(version.strip(), flush=True)
    async with AsyncExitStack() as servers:
        server = await servers.enter_async_context(await listen(0))
        ssh_port = server.get_port()
        with socket.socket() as available:
            available.bind((LOOPBACK, 0))
            local_port = available.getsockname()[1]

        with ssh_config(directory, ssh_port, host_key, client_key):
            tunnel = subprocess.Popen([
                *POWERSHELL, ROOT / "deploy/windows/tunnel.ps1", "-MacHost", "lumine-tunnel-fixture",
                "-MacUser", "fixture", "-LocalPort", str(local_port), "-ModelPort", str(model_port),
                "-SshPort", str(ssh_port),
            ], cwd=directory, env={**os.environ, "PATH": str(openssh) + os.pathsep + os.environ["PATH"]})
            try:
                await wait_listener(local_port, listening=True)
                await asyncio.to_thread(probe, directory, local_port, token, "blue", "w")
                assert len(connections) == 1
                server.close()
                connections[0].abort()
                await asyncio.wait_for(server.wait_closed(), timeout=5)
                await wait_listener(local_port, listening=False)
                print("The local tunnel listener closed after the SSH disconnect.", flush=True)
                await servers.enter_async_context(await listen(ssh_port))
                await wait_listener(local_port, listening=True)
                await asyncio.to_thread(probe, directory, local_port, token, "red", "d")
                assert len(connections) == 2 and tunnel.poll() is None
            finally:
                if tunnel.poll() is None:
                    subprocess.run(["taskkill.exe", "/PID", str(tunnel.pid), "/T", "/F"], check=True, timeout=10)
                    tunnel.wait(timeout=5)
            await wait_listener(local_port, listening=False)
            await asyncio.wait_for(connections[-1].wait_closed(), timeout=5)
    print("Verified reconnection on the same port and shutdown of the owned tunnel.", flush=True)


if __name__ == "__main__":
    if os.name != "nt" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        raise SystemExit("Run this test on a disposable GitHub-hosted Windows runner.")
    model = ColorModel()
    secret = secrets.token_urlsafe(24)
    with tempfile.TemporaryDirectory() as tmp, serve(fixture_app(model, secret)) as url:
        asyncio.run(verify(Path(tmp), urlsplit(url).port, secret))
    assert [(size, key) for _, size, key in model.inputs] == [((1280, 720), "W"), ((1280, 720), "D")]
