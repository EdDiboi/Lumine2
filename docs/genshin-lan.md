# Run Genshin on Windows and Lumine 2 on an Apple Silicon Mac

Windows captures the selected display, encodes a 16:9 JPEG at 1280 × 720 by default and sends it over the LAN. The Mac runs the vision encoder and language model with MLX on Metal. It returns six keyboard and mouse action slices, which Windows validates and plays in the game. A normal session has one client and one loaded model.

Install the **same revision of this fork on both computers**, then open a terminal in the repository root on each. Use `git rev-parse HEAD` on both to compare. Internet access is needed to obtain the checkout, packages and official model. With those installed, the agent can start and perform inference with only the LAN available. Genshin itself requires access to its game servers. The saved-image check below can run with the WAN disconnected.

Use the following commands for a fresh checkout on either machine.

```sh
git clone https://github.com/EdDiboi/Lumine2.git
cd Lumine2
```

## 1. Prepare the Mac

The pinned environment targets an Apple Silicon Mac, macOS 15 or later and native arm64 CPython 3.12. The original checkpoint needs about 19.3 GB on disk for its weights alone. Allow additional space for dependencies, download caches and temporary files. The target machine has 128 GB of unified memory. Its exact chip, memory bandwidth and thermal conditions affect the attainable frame rate.

If using Homebrew, install Python with `brew install python@3.12`. For the settings used in the published Genshin playthrough, use the [story-run setup](#match-the-published-genshin-story-run). For the short English connectivity check, run the English setup once.

```bash
PYTHON="$(brew --prefix python@3.12)/bin/python3.12" bash deploy/macos/setup.sh --download en
```

With `python3.12` already on PATH, use `bash deploy/macos/setup.sh --download en`. The script installs pinned dependencies into `deploy/macos/.venv`, runs a small Metal calculation and downloads the complete English checkpoint into `~/models/Lumine2-EN`. For Chinese use `--download cn` and start with `--model-path "$HOME/models/Lumine2"`. For either language, set `LUMINE_MODEL_PATH` before setup and start to use a different directory. To use an existing local checkpoint, run setup without `--download` and point start at the directory containing the shard index, all four safetensor shards, tokenizer, chat template and processor configuration.

The setup script pins the English snapshot to `6bad6ea536dd9464fdc27b0953f494fe3b519bbb` and the original snapshot to `64536d015fde3c5b519b05b314ada4c64beb646f`. Both load directly from the downloaded directory. [English model](https://huggingface.co/LumineResearch/Lumine2-EN/tree/6bad6ea536dd9464fdc27b0953f494fe3b519bbb) · [Original model](https://huggingface.co/LumineResearch/Lumine2/tree/64536d015fde3c5b519b05b314ada4c64beb646f)

The original BF16 model is the default for a 128 GB Mac. To compare memory use, latency and gameplay quality with 8-bit inference, make a local copy in MLX affine format. Allow space for both copies. Run once from the repository root into a new destination directory.

```bash
HF_HUB_OFFLINE=1 deploy/macos/.venv/bin/python -m mlx_vlm convert \
    --hf-path "$HOME/models/Lumine2-EN" --mlx-path "$HOME/models/Lumine2-EN-8bit" \
    --quantize --q-bits 8 --q-group-size 64
```

Select the converted model with `bash deploy/macos/start.sh --model-path "$HOME/models/Lumine2-EN-8bit"`. For a 4-bit comparison, change the conversion arguments to `--q-bits 4` and `--mlx-path "$HOME/models/Lumine2-EN-4bit"`, then start with that new model path. The complete 4-bit model ran on Metal in the hosted validation. Repeat the same benchmark and game task for each precision. Quantization changes the weights and can change the chosen actions.

Start on loopback. Leave this terminal open. The first startup loads weights and builds the action grammar.

```bash
bash deploy/macos/start.sh
```

In a second Mac terminal, run `curl --fail http://127.0.0.1:8000/health` after the service starts listening. Check that the response reports `runtime.framework` as `MLX`, `runtime.device` as `Device(gpu, 0)` for Metal, and your chosen history settings. The Windows launcher also prints this configuration. For sustained operation on AC power, `caffeinate -i bash deploy/macos/start.sh` holds an idle-sleep assertion for the life of the server. Keep the Mac ventilated and its lid open if applicable.

### Match the published Genshin story run

The creators completed the Mondstadt storyline in 14.3 hours with Genshin on an RTX 3060 PC and the original `LumineResearch/Lumine2` model on a remote NVIDIA H100. The CUDA server used FP8 weights and a BF16 KV cache. The released CUDA launcher defaults to an FP8 cache, so use `KV_CACHE_DTYPE=bf16` to reproduce the evaluation on an H100. The 136 ms RTX 5090 D v2 result and the faster dual-H100 timings are separate performance benchmarks. [Evaluation setup](https://arxiv.org/html/2612.02332#S8.SS0.SSS0.Px1) · [Genshin outcome](https://arxiv.org/html/2612.02332#S8.SS1.SSS3) · [Latency benchmarks](https://arxiv.org/html/2612.02332#S6.SS2)

For a 128 GB Apple Silicon Mac, use the original released BF16 weights and select the authors' gameplay settings. Run these commands from the repository root with native `python3.12` on PATH. The installer uses `cn` to select the original checkpoint. A previous English installation can keep its weights in `~/models/Lumine2-EN`.

```bash
LUMINE_MODEL_PATH="$HOME/models/Lumine2" bash deploy/macos/setup.sh --download cn
bash deploy/macos/start.sh --model-path "$HOME/models/Lumine2" --reasoning \
    --max-len 131072 --history-frames 120 --reasoning-history-rounds 15 \
    --force-thinking-steps 120
```

The server samples actions at temperature 1.0 and top-p 0.99, and thoughts at temperature 1.0 and top-p 0.95. On the Mac, `curl --fail http://127.0.0.1:8000/health` should report `reasoning: true`, a 120-frame window, 15 reasoning episodes, and `runtime.output_weight_dtype` of `bfloat16`. The default `--checkpoint-loading auto` evaluates dense BF16 weights a layer at a time and keeps them resident for inference. On your BF16 setup, check that `runtime.checkpoint_loading` reports `layerwise`. Quantized checkpoints use eager loading by default. An explicit `--checkpoint-loading eager` or `--checkpoint-loading layerwise` selects a method for comparison. For daily use, repeat the start command with the same model path and flags. The standard hosted Mac had 7.52 GB of memory. It generated a full BF16 action with a disk-streaming diagnostic and completed 720p replays with a 4-bit model. Its resident BF16 service reached health, then exceeded the 900 s limit on the first 720p observation. Use the saved-image benchmark on your 128 GB Mac to measure resident BF16 there. [Hardware results](apple-validation.md#original-story-checkpoint-and-long-session-checks)

After connecting the hosts and installing the Windows client below, launch with `.\deploy\windows\start.ps1 -Language en -FrameHeight 720 -MaxSteps 5` for an English HUD. Use `-Language cn` for a Chinese HUD, adding `-ProcessName GenshinImpact.exe` if using Chinese in the international client. The prompt language follows the HUD. Both Windows profiles connect to the same Mac checkpoint. Use `-MaxSteps 0` for ongoing play after checking the first actions.

At the authors' target of five observations per second, 120 frames cover about 24 seconds. The Mac uses MLX/Metal and the published BF16 weights. Its sustained latency with these history settings and its ability to progress through the story require a live test on your Mac and PC. Section 5 includes the replay benchmark and the in-game checks.

## 2. Connect the two hosts

### SSH tunnel

Use a wired LAN when available. On macOS, open **System Settings → General → Sharing → Remote Login**, grant access to your Mac account and note its short account name. Find the Mac's LAN address in **Network → active interface → Details → TCP/IP**. Reserve the IP in DHCP if it changes often. With this route, only SSH needs LAN access and the model listener stays on Mac loopback.

In a dedicated Windows PowerShell window, replace the example Mac account and IP. First connect interactively and compare the displayed host-key fingerprint with the matching host key on the Mac, for example `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`.

```powershell
ssh macuser@192.168.1.40 exit
```

For automatic reconnection, authorize a Windows SSH key. If you need a key, run `ssh-keygen -t ed25519` on Windows and choose an unused key path. On the Mac run `install -d -m 700 ~/.ssh`, then append the single line from the Windows **.pub** file to `~/.ssh/authorized_keys` and run `chmod 600 ~/.ssh/authorized_keys`. For a passphrase-protected key, start the Windows OpenSSH Authentication Agent service and run `ssh-add` with the private key path. An existing key listed in the Windows agent works too. The following first verifies noninteractive login, then opens the tunnel.

```powershell
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes macuser@192.168.1.40 exit
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\windows\tunnel.ps1 -MacHost 192.168.1.40 -MacUser macuser
```

Keep that window open. SSH sends keepalives and the script reconnects on the same local port with a 1 to 15 s backoff. Ctrl+C stops it. The Windows client uses `http://127.0.0.1:8000`. To use a different Windows port, pass `-LocalPort 8800` and launch the client with `-ServerUrl http://127.0.0.1:8800`. To change the Mac listener port, pass `--port` to Mac start and the same value as `-ModelPort` to the tunnel.

For one interactive session using password authentication, run `ssh -N -T -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 macuser@192.168.1.40` and reconnect it manually if the link drops.

### Direct HTTPS on the private LAN

Use this route if you want a direct connection without an SSH forward. Bind the server to the Mac's specific private interface IP. Direct service requires TLS and a bearer token. Restrict incoming TCP on that port to the Windows host through your LAN firewall or access-control rules. Leave router port forwarding off. Replace both example IPs in the commands below with the actual Mac IP.

Use a TLS certificate with the Mac IP in its subject alternative names. The following generates one with `mkcert` installed on the Mac (`brew install mkcert`). Keep the private keys on the Mac. These commands create new credentials for a first installation.

```bash
umask 077
mkdir -p "$HOME/.config/lumine2"
cd "$HOME/.config/lumine2"
mkcert -cert-file server.pem -key-file server-key.pem 192.168.1.40
openssl rand -hex 32 > token
cp "$(mkcert -CAROOT)/rootCA.pem" ca.pem
```

Copy **only `ca.pem` and `token`** to a directory accessible only to your Windows account, using an authenticated transfer or removable storage. Give the Windows client that CA file directly. On the Mac, return to the repository root and start the server.

```bash
export MODEL_API_KEY_FILE="$HOME/.config/lumine2/token"
bash deploy/macos/start.sh --host 192.168.1.40 --port 8000 \
    --tls-certfile "$HOME/.config/lumine2/server.pem" \
    --tls-keyfile "$HOME/.config/lumine2/server-key.pem"
```

On Windows, set these values in the PowerShell window you use to launch the client. Update the paths to match the actual file locations.

```powershell
$env:MODEL_API_KEY_FILE = "$env:LOCALAPPDATA\Lumine2\token"
$env:REQUESTS_CA_BUNDLE = "$env:LOCALAPPDATA\Lumine2\ca.pem"
$server = 'https://192.168.1.40:8000'
```

Pass `-ServerUrl $server` to each Windows launcher command in the next section. For a token rotation, replace the token on both hosts and restart the Mac process. An explicit `MODEL_API_KEY` environment value takes precedence over the file.

## 3. Install and check Windows

Use x64 Windows 10 or 11 with an interactive desktop. Run the following from the repository root in the PowerShell window you will use for the client. The process-scoped execution policy applies to this window. The installer reuses or provisions x64 CPython 3.13, creates `client/.venv` and installs the pinned Windows client dependencies.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\client\install.ps1 -GenshinLan
.\deploy\windows\start.ps1 -CheckServer
```

The check sends one repository screenshot through the normal Genshin prompt, model and action parser. Success prints **six action slices** and exits without opening a game or issuing input. To use a saved Genshin observation, add `-Screenshot C:\captures\genshin.png`. To test inference offline, repeat with the LAN intact and upstream internet disconnected. Restore internet connectivity for the game.

## 4. Run Genshin

Start Genshin manually, finish login, enter a playable scene and use the default keyboard/mouse bindings. Match the HUD language to the selected prompt. Use 1920 × 1080, 100% Windows display scaling, default mouse sensitivity and **Enhance pointer precision** off. Use a dedicated desktop and keep the game visible on the chosen monitor. The capture covers the selected display, including any overlays.

In your Windows client PowerShell window, start a supervised five-observation run. Switch to the game during the five-second countdown.

```powershell
.\deploy\windows\start.ps1 -MaxSteps 5 -Instruction 'Walk toward the current quest marker'
```

The English profile focuses `GenshinImpact.exe`. Use `-Language cn` for the Chinese prompt and `YuanShen.exe`. Override the executable with `-ProcessName` if the HUD language differs from the executable's region. Use `-MonitorIndex 2` for the second display. Verify that the game responds on screen and that controls release when focus changes. Press **Ctrl+F12** globally or **Ctrl+C** in the client terminal to stop. Exercise the hotkey early in a bounded run before starting a long session.

The Mac starts in Instant mode with a two-frame window. To try a quest with planning and episodic memory, stop the client, restart the Mac service with Adaptive Thinking and reconnect the client. For example, this configuration gives the model up to six recent frames and two retained reasoning episodes. Measure its response time with your chip and your game scene.

```bash
bash deploy/macos/start.sh --reasoning --history-frames 6 --history-trim 2 \
    --reasoning-history-rounds 2 --max-len 16384
```

After verification, `-MaxSteps 0` runs until stopped. The launcher logs actions, timings, instructions and server settings under `client/execution_data/`. Add `-LogFrames` to retain screenshot data during a short diagnostic run. Check disk usage and handle saved captures as private data. Stop the Windows client first, then the tunnel, and press Ctrl+C in the Mac service terminal to release model memory.

## 5. Measure and tune

From the Windows repository root, run a timed replay against the Mac while the gameplay client is stopped.

```powershell
.\client\.venv\Scripts\python.exe tests\lan\benchmark.py --server-url http://127.0.0.1:8000 --warmup 5 --samples 100 --rate-hz 5
```

For direct TLS, pass `--server-url $server`. The benchmark alternates two saved images and reports JPEG encode time, request latency, frame-to-parsed-action p50/p95/p99, completed Hz, bytes transferred and turns exceeding 200 ms. Use `--rate-hz 0` for unpaced throughput. The 5 Hz observation target leaves 200 ms per turn and the six action slices span that interval. Windows capture, physical input and Genshin progression require a separate live trial. Throughput at any given latency depends on the Mac and your LAN.

The Windows client waits up to 240 s for an Apple frame response by default. This accommodates the two measured cold starts on memory-constrained hosted Macs. A new frame connection has a 5 s connection timeout. The general request timeout is 60 s and the default output budget is 512 tokens. Set `$env:MODEL_FRAME_TIMEOUT = '300'` for a longer model deadline, or `$env:MODEL_MAX_TOKENS = '96'` for a smaller output budget. An explicit `MODEL_TIMEOUT` applies to every request unless `MODEL_FRAME_TIMEOUT` overrides the frame response deadline. These settings apply to subsequent launcher and benchmark processes in the same PowerShell window. The Mac enforces a maximum of 512 generated tokens. A smaller budget gives a thought less room before the decoder must complete the action. The model usually ends an Instant reply well before the default cap.

The Mac uses the upstream sampling defaults. Action tokens use temperature 1.0 and top-p 0.99. Thought tokens use temperature 1.0 and top-p 0.95. The client prints the active settings at connection. For a repeatable comparison on the same Mac, start with `--seed 42` and replay the same observation sequence with the same model and settings. Each new session restarts the seeded generator. To compare greedy decisions, start with `--action-temperature 0 --reasoning-temperature 0`. To adjust the nucleus probability, use `--action-top-p` or `--reasoning-top-p`.

| Observation | Adjustment to test |
|---|---|
| Request time varies on Wi-Fi or JPEG sizes are large | Use Ethernet, then compare `-JpegQuality 85` with the default of 95 in a bounded game run. Check HUD text remains legible. |
| Vision processing takes too long | Benchmark at `--frame-height 720`, `540` and `360`, holding JPEG quality and history fixed. Compare p95 frame-to-action time and turns exceeding 200 ms. The corresponding JPEG sizes are 1280 × 720, 960 × 540 and 640 × 360. |
| Inference dominates or the agent acts on an old scene | Start with Instant mode and `--history-frames 2`. Try `--history-frames 1` for a speed baseline. Try the Windows `-CaptureAfterAction` option to take a fresh observation after action execution. |
| The game needs longer context | Increase `--history-frames` and measure p95 again. On a longer window `--history-trim N` drops N old action frames at overflow, permitting more steps between cache rebuilds. A larger trim temporarily retains fewer frames. |
| The task needs planning or remembering older events | Restart with `--reasoning --reasoning-history-rounds 2`. The default thinking interval of 0 lets the model choose when to think. A positive `--force-thinking-steps` schedules an occasional thought. Compare warm and reasoning turns separately. |
| Slow first result, log growth, memory pressure or swap | Keep the loaded Mac process running between sessions, close other memory-heavy apps, watch Activity Monitor's Memory Pressure over a sustained run and track free disk space on Windows. Adjust history before increasing the default 8192-token context limit. |

For physical acceptance, keep the Mac chip model, macOS version, checkpoint revision, mode, history, Windows display settings and connection type with the results. Run saved-image checks on both hosts' normal network settings, then a bounded live run. Check focus loss, Ctrl+F12, recovery after closing the tunnel, and two consecutive fresh sessions. Re-run the benchmark at thermal steady state and record completed Hz, latency percentiles and deadline misses. A short run showing six valid slices establishes connectivity and decoding. A sustained supervised game session establishes whether its actions advance the intended task.

To assess a lower resolution, run `.\deploy\windows\start.ps1 -FrameHeight 540 -MaxSteps 100 -LogFrames` from the same in-game starting point as your 720-pixel baseline. Give both runs the same short task, such as walking to a quest marker and selecting a named dialogue option. Compare the fine HUD text and quest-marker detail in the saved frames, whether the agent selects the correct option and how long it takes. Compact logs also include the JPEG width and height in `encoded_resolution`. Use `-FrameHeight` with `-CheckServer` to compare saved images without controlling the game.

## Troubleshooting

| Symptom | Check |
|---|---|
| No matching Mac wheel or Metal initialization fails | Check `uname -m` returns `arm64`, `sw_vers -productVersion` and the Python version/architecture. Move an old incompatible `deploy/macos/.venv` aside and rerun setup with native Python. |
| Missing weights, processor or special tokens | Verify `--model-path` identifies the actual Lumine2 checkpoint. Rerun the matching setup download to complete an interrupted snapshot. The generic base Qwen checkpoint lacks the Lumine action vocabulary. |
| Tunnel refuses or times out | Run the Mac loopback health check first. Check Remote Login, the Mac IP, SSH account access and the two forwarded ports. If `ssh` is missing on Windows, install the built-in OpenSSH Client optional feature. |
| HTTPS certificate, 401 or bind error | Match the IP used in the URL to the certificate and to the Mac interface. Check the CA path and token file in the same PowerShell process. For a direct connectivity test run `Test-NetConnection 192.168.1.40 -Port 8000`. |
| Session already active or slot busy | Stop other clients and benchmarks. A disconnected client can leave a lease until its idle timeout (default 60 s). Wait for the current request to finish, then retry after expiry. |
| Client cannot capture or focus | Confirm the game process in Task Manager, select its monitor, and restore the game on the local interactive desktop. Check focus during the countdown and that the game accepts normal keyboard and mouse input. |
| Screen check succeeds but Windows reports an input press or release failure | Windows limits input across process integrity levels. Check the client and game are running in the same interactive user session with matching privilege levels. Confirm a normal keystroke reaches the focused game before retrying. |
| All six action slices contain zero movement and no keys | The model selected an idle action. Check that the prompt matches the HUD language and the capture shows a playable scene. Try a concrete instruction across several observations, then the Adaptive Thinking settings above. To test Windows input independently, run `.\client\.venv\Scripts\python.exe tests\lan\windows_desktop.py` with the game closed. It opens its own window, sends a W press and release, and checks that the image changes. |
| Valid check but poor gameplay response | Compare the saved-image latency with the live JSONL actions. Check HUD language, model path, controls, focus, observation age and timing. Try the history and capture options above with a short supervised task. |

See `bash deploy/macos/start.sh --help` and `.\client\.venv\Scripts\python.exe -m lumine2_client --help` for all runtime switches. [Windows configuration and logs](../client/docs/CONFIGURATION.md)

## Reproduce or update dependency pins

The Mac requirements are resolved for native macOS 15 arm64, Python 3.12. The Windows requirements are resolved from the client package for x64 Python 3.13. To refresh them with uv, run these commands from the repository root, review the version changes and repeat the native setup, saved-image and game checks.

```bash
MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile --python-platform aarch64-apple-darwin --python-version 3.12 --only-binary :all: --no-header --no-annotate deploy/macos/requirements.in -o deploy/macos/requirements.txt --upgrade
uv pip compile --python-platform x86_64-pc-windows-msvc --python-version 3.13 --only-binary :all: --no-header --no-annotate client/pyproject.toml -o deploy/windows/requirements.txt --upgrade
```
