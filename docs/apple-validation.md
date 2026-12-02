# Apple Silicon architecture and validation

The Mac runs the image encoder and language model from the local Lumine2 checkpoint. Windows owns the game window, capture, emergency stop and input timing. The Mac sends model output to the Windows client, which parses and validates it before passing it to the input scheduler. Follow the [two-host deployment guide](genshin-lan.md) to install and connect the machines.

## Runtime choices

| Option investigated | Deployment decision |
|---|---|
| Existing SASH CUDA engine | Keep it for NVIDIA users. Its Triton, CUDA graph, FP8, speculative decoding and attention kernels depend on CUDA. Changing a device string would leave those dependencies in the execution path. |
| PyTorch MPS | Provides Metal acceleration for supported PyTorch operators. The upstream engine calls custom kernels directly. An MPS implementation would need a separate execution path for the image tower, gated recurrent layers, attention and decoding. |
| MLX and mlx-vlm | Use mlx-vlm's Qwen3.5 image tower, language layers, processor, weight loader and Metal kernels. Both the released BF16 checkpoint layout and MLX affine-quantized weights can use the same inference code. The trained Lumine tokenizer and action grammar are required. |
| Custom Metal or GGUF runtime | A custom Metal implementation would duplicate model kernels. A separate GGUF backend would also need a validated multimodal conversion, projector, tokenizer and stateful game protocol. MLX keeps the official weights as the primary deployment artifact. |

The Apple backend renders the checkpoint's chat template with the same assistant header as SASH. It computes multimodal rotary positions, uses the upstream action grammar, and validates a complete action before committing history. Instant mode selects action tokens directly. Adaptive Thinking can retain a bounded number of episodes and clear the recent action segment after a thought. Apple decoding is greedy. CUDA's phase-specific sampling, multi-token speculative decoding and streaming are specific to the existing server.

### Memory and latency

The official BF16 checkpoint occupies about 19.3 GB on disk. Runtime memory also includes activations, the visual encoder, the language caches and retained image features. The Mac loads one model for the session and the server schedules one generation at a time. The context limit, image window and episode count bound retained state. A Mac with 128 GB can hold the original weights while leaving room for these buffers. Available memory alone does not establish the speed of the particular chip.

- Each Windows observation is resized to 1280 × 720 and JPEG-encoded once. The Mac's negotiated frame endpoint takes the JPEG body directly. The prompt is sent at session setup. An upstream CUDA endpoint still receives its existing JSON completion request.
- Each retained observation stores image features on the Mac. The decoder reuses its previous language cache when the token sequence and image identities match. A prompt change or window slide invalidates the corresponding prefix. This matters for Qwen3.5's recurrent state as well as its attention cache.
- The Apple backend projects the last hidden state onto grammar-relevant output rows during action generation. It uses the full output head during a thought. Cold and sliding prefill run in chunks to limit transient allocations.
- `--history-frames` includes the current frame. `--history-trim 1` slides one frame at a time. For a longer window, increasing the trim removes older frames together and gives subsequent turns a chance to reuse the language cache. Benchmark at a full window as well as immediately after startup.
- Windows still schedules six input slices per action over about 200 ms. Network, vision encoding, language prefill and decoding all consume time before an action is available. The RTX timings in the project README were measured on different hardware.

## What to measure on the two computers

1. Use the Windows launcher's screenshot check before opening the game. It exercises authentication, JPEG transport, real model generation and client parsing without sending input.
2. Run the benchmark against the live Mac endpoint with the same prompt, checkpoint, mode and history settings you plan to use. Record chip, OS, model revision, connection type, frame size, p50/p95/p99 response times and fraction over 200 ms. The two fixed screenshots make configurations comparable.
3. Start with a five-step Genshin run. Check that the capture follows the chosen monitor, the game receives the intended input, and Ctrl+F12 releases it. Test a connection interruption with no keys held, then repeat while moving. Confirm that recovery starts with a fresh observation.
4. Run a longer session past multiple history-window slides. Watch macOS memory pressure and swap, inference delays and Windows log growth. Compare actual in-game response times and task progress with the screenshot benchmark. Windows `--no-frame-log` retains action and timing records and reduces disk use.
