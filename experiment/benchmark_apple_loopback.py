"""Benchmark two-frame Instant replay through the local Apple HTTP service.

Run once per configuration, in a fresh process. Use --reference with an
unprepared loopback report at the same gap, or a benchmark_apple_replay.py
report. Latency starts before JPEG encoding and ends after parsing the reply.
The inter-reply interval includes the actual delay since the previous reply.
A 0 ms gap models back-to-back slow requests, 200 ms models waiting for an
action batch before observing again. No game, capture, or input devices.
"""

import argparse
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import time
from unittest.mock import patch
from xml.parsers.expat import ExpatError


DOWN_LAYOUTS = ("fixed", "depth32_rolling", "strip1", "strip4", "strip8")
MLP_THREADS = {"transpose": 128, "transpose_rolling": 128, "feed2": 64, "feed4": 128,
               "rows2": 64, "rows4": 128, "rows_wide": 128, "rows_high": 128,
               "rows_wide_keys": 128, "rows_high_keys": 128, "slab64": 64, "slab64_shared": 64,
               "exchange64": 64, "exchange96": 64, "exchange128": 64}
ROW_LAYOUTS = tuple(mode for mode in MLP_THREADS if mode.startswith("rows"))
SLAB_LAYOUTS = ("slab64", "slab64_shared", "exchange64", "exchange96", "exchange128")
MLP_LAYOUTS = tuple(MLP_THREADS)


def requested_prefill():
    """Record recognized schedule requests independently of runtime eligibility."""
    gate = os.environ.get("LUMINE_PREFILL_GATE")
    split = os.environ.get("LUMINE_SPLIT_Z")
    query = os.environ.get("LUMINE_QUERY_PANELS")
    layouts = ("rectangular", "depth32", "strided", "paired", "square", "depth32_rolling",
               "rolling_square", "dual32", "depth64_shared", "rolling_reverse", "packed_square", "packed_reverse")
    split_modes = ("shared", "k32", "k32_front", "k32_both", "k32_right", "k32_quartet", "k32_quartet16")
    split_label = "direct" if split == "1" else split if split in split_modes else "default"
    output = os.environ.get("LUMINE_PREFILL_OUTPUT")
    down = os.environ.get("LUMINE_PREFILL_DOWN")
    options = dict(gate=gate if gate in layouts else "default",
                   output=output if output in ("fixed", "depth32", "depth32_rolling", "rolling_square") else "default",
                   split_z=split_label,
                   query_panels=query in ("1", "compact"), compact_gate=query == "compact",
                   inline_v=os.environ.get("LUMINE_GDN_RAW_V") == "1")
    if os.environ.get("LUMINE_GDN_FULL_K32") == "1":
        options["full_k32"] = True
    right = os.environ.get("LUMINE_GDN_RIGHT_V")
    if right in ("1", "quartet", "quartet16"):
        options["right_v"] = "right" if right == "1" else right
    joint = os.environ.get("LUMINE_GDN_JOINT")
    if joint in ("1", "pair", "shared", "span16", "packed16", "xor16", "head", "zip", "decay", "ctrl16", "ctrl32"):
        options["joint"] = "single" if joint == "1" else joint
    if down in DOWN_LAYOUTS:
        options["down"] = down
    mlp = os.environ.get("LUMINE_PREFILL_MLP")
    if mlp in MLP_LAYOUTS:
        options["mlp"] = mlp
    return options


def joint_request(options):
    """Check a diagnostic request before loading the checkpoint."""
    if "joint" not in options or os.environ.get("LUMINE_PACKED_PREFILL") != "1":
        raise ValueError("Joint verification needs LUMINE_PACKED_PREFILL=1 and a valid LUMINE_GDN_JOINT mode")
    if os.environ.get("LUMINE_SPLIT_Z") or options["inline_v"] or "right_v" in options:
        raise ValueError("Unset LUMINE_SPLIT_Z and the inline V settings for joint verification")
    return options["joint"]


def check_joint(turns, mode, full_k32):
    """Check graph selection on every full active panel in this diagnostic replay."""
    panels = 0
    for turn in turns:
        for call in turn["prefill_calls"]:
            if call["rows"] not in (895, 896):
                continue
            # The first of 24 recurrent layers retains its image path.
            counts = call.get("joint", {})
            if (counts != {mode: 23} or type(counts[mode]) is not int
                    or call.get("full_k32", {}) != ({"right": 23} if full_k32 else {})):
                raise ValueError(f"Unexpected joint selection at frame {turn['index']} with {call['rows']} rows")
            panels += 1
    if not panels:
        raise ValueError("Joint verification needs an active panel of 895 or 896 rows")
    return panels


def mlp_request(options):
    if options.get("mlp") not in MLP_LAYOUTS:
        raise ValueError("Set LUMINE_PREFILL_MLP to one of " + ", ".join(MLP_LAYOUTS))
    if os.environ.get("LUMINE_PREFILL_GATE") or os.environ.get("LUMINE_PREFILL_DOWN"):
        raise ValueError("Unset LUMINE_PREFILL_GATE and LUMINE_PREFILL_DOWN for paired MLP verification")
    return options["mlp"]


def check_mlp(turns, mode):
    """Count graph construction on all 32 layers, including the lazy final output."""
    panels = 0
    for turn in turns:
        for call in turn["prefill_calls"]:
            if call["rows"] not in (895, 896):
                continue
            gate = f"{mode}/{MLP_THREADS[mode]}"
            down = gate if mode in ROW_LAYOUTS + SLAB_LAYOUTS else "transpose/64"
            for stage, key in (("gate", gate), ("down", down)):
                counts = call.get(stage, {})
                if counts != {key: 32} or type(counts[key]) is not int:
                    raise ValueError(f"Unexpected {stage} selection at frame {turn['index']} with {call['rows']} rows")
            panels += 1
    if not panels:
        raise ValueError("Paired MLP verification needs an active panel of 895 or 896 rows")
    return panels


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout supplying the server, client and loopback fixture")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True, help="Numbered 1280 x 720 PNGs")
    parser.add_argument("--offset", type=int, default=85)
    parser.add_argument("--frames", type=int, default=26)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gap-ms", type=int, default=0, help="Delay after each parsed reply, in ms")
    parser.add_argument("--prepare-next-frame", action="store_true")
    parser.add_argument("--trace-prefill", action="store_true",
                        help="Count projection and split-Z graph calls per prefill. Diagnostic runs affect timings.")
    parser.add_argument("--require-joint", action="store_true",
                        help="Enable tracing and require 23 joint calls on every full active panel")
    parser.add_argument("--require-mlp", action="store_true",
                        help="Enable tracing and require 32 matching gate and down calls per full active panel")
    parser.add_argument("--gpu-accounting", action="store_true",
                        help="Report GPU time for this process and other clients during the replay")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument("--reference", type=Path, help="Check exact agreement with a previous run")
    args = parser.parse_args()
    if args.require_joint or args.require_mlp:
        args.trace_prefill = True
        try:
            if args.require_joint:
                joint_request(requested_prefill())
            if args.require_mlp:
                mlp_request(requested_prefill())
        except ValueError as exc:
            parser.error(str(exc))
    if args.frames < 3 or args.offset < 0:
        parser.error("Supply at least three frames and a nonnegative offset")
    if not 0 <= args.gap_ms < 60000:
        parser.error("Gap must be nonnegative and shorter than the 60 s session timeout")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    if args.output.exists():
        parser.error("Choose a new output file")
    return args


def gpu_sample():
    """Read cumulative AGX counters. Keep only registry IDs and the replay/other split in memory."""
    try:
        start = time.monotonic_ns()
        raw = subprocess.check_output(
            ["/usr/sbin/ioreg", "-a", "-r", "-c", "AGXDeviceUserClient", "-d", "1", "-l"],
            stderr=subprocess.DEVNULL, timeout=3)
        stamp = (start + time.monotonic_ns()) // 2
        clients = plistlib.loads(raw)
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, ExpatError, ValueError):
        return None
    if not isinstance(clients, list):
        return None
    counters = {}
    for client in clients:
        if not isinstance(client, dict) or not client.get("AppUsage"):
            continue
        name = client.get("IOUserClientCreator")
        owner = re.match(r"pid ([0-9]+),", name) if isinstance(name, str) else None
        entry = client.get("IORegistryEntryID")
        usage = client["AppUsage"]
        if not owner or type(entry) is not int or not isinstance(usage, list):
            return None
        if any(not isinstance(row, dict) or type(row.get("accumulatedGPUTime")) is not int
               or row["accumulatedGPUTime"] < 0 for row in usage):
            return None
        counters[entry, owner[1] == str(os.getpid())] = sum(row["accumulatedGPUTime"] for row in usage)
    return stamp, counters


def gpu_interval(before, after):
    """Aggregate only clients present at both endpoints. GPU work can overlap."""
    if before is None or after is None:
        return None
    start, first = before
    end, last = after
    elapsed = end - start
    if elapsed <= 0:
        return None
    matched = {k for k in first.keys() & last.keys() if last[k] >= first[k]}
    if not any(own for _, own in matched):
        return None
    replay = sum(last[k] - first[k] for k in matched if k[1])
    other = sum(last[k] - first[k] for k in matched if not k[1])
    return dict(interval_ms=round(elapsed / 1e6, 3), replay_gpu_ms=round(replay / 1e6, 3),
                other_gpu_ms=round(other / 1e6, 3), other_gpu_ms_per_second=round(other * 1000 / elapsed, 3),
                unmatched_clients=len(first.keys() | last.keys()) - len(matched))


def measure(client, prompt, images, gap_ms):
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.inference import process_frame

    # No disk I/O, score hashing, or device barriers between replies. A barrier
    # here would hide queued work that the next HTTP request has to wait for.
    samples = []
    previous = None
    system = {"role": "system", "content": prompt}
    for i, image in enumerate(images):
        if previous is not None and gap_ms:
            deadline = previous + gap_ms * 1_000_000
            # A single long sleep can overshoot by several ms on macOS.
            # Sleep in decreasing steps to the same deadline, without spinning.
            while (remaining := deadline - time.perf_counter_ns()) > 0:
                delay = remaining / 2 if remaining > 100_000 else remaining
                time.sleep(delay / 1e9)
        start = time.perf_counter_ns()
        jpeg = process_frame(image, 95, frame_height=720)
        encoded = time.perf_counter_ns()
        reply = client.complete_frame(jpeg, system, observation_index=i)
        thought, slices = parse_output(reply)
        finish = time.perf_counter_ns()
        if thought or len(slices) != 6:
            raise ValueError(f"Expected six Instant slices at observation {i}")
        timing = client.last_request_timing.get("server_timing", {})
        if "generate_ms" not in timing or timing.get("replayed"):
            raise RuntimeError(f"Missing timing or repeated response at observation {i}")
        samples.append((jpeg, reply, slices, dict(
            wall_ms=(finish - start) / 1e6,
            encode_ms=(encoded - start) / 1e6,
            gap_ms=None if previous is None else (start - previous) / 1e6,
            interreply_ms=None if previous is None else (finish - previous) / 1e6,
            server=timing,
        )))
        previous = finish
    return samples


def summarize(turns):
    import numpy as np

    # The first two turns fill the window. Count each interval that ends on
    # a slide, including the first slide's delay after the second reply.
    warm = turns[2:]

    def stats(values):
        return dict(mean_ms=round(float(np.mean(values)), 3),
                    p50_ms=round(float(np.median(values)), 3),
                    p95_ms=round(float(np.percentile(values, 95)), 3))

    def prefill_stats(values):
        # Timing fields arrive in milliseconds at microsecond resolution.
        # Round the sum before testing the strict threshold on each slide.
        return dict(**stats(values), under_200_ms=sum(round(ms, 3) < 200 for ms in values))

    def language(samples):
        active = [t["server"]["prefill_ms"] for t in samples]
        # Some older backends do not report worker wait.
        waits = [t["server"].get("queue_ms") for t in samples]
        queue = queued = None
        if all(ms is not None for ms in waits):
            queue = stats(waits)
            queued = prefill_stats([ms + q for ms, q in zip(active, waits, strict=True)])
        return dict(slides=len(samples), prefill=prefill_stats(active), queue=queue, prefill_with_queue=queued)

    def preparation(samples):
        # A long preparation can overlap JPEG encoding. Measure the actual
        # queue separately instead of inferring it from the client delay.
        prepared = [t for t in samples if t["prepared_tokens"] > 0]
        if not prepared:
            return None
        sizes = [t["prepared_tokens"] for t in prepared]
        return dict(slides=len(prepared), min_rows=min(sizes), max_rows=max(sizes),
                    over_gap=sum(t["prepare_ms"] > t["gap_ms"] for t in prepared),
                    **stats([t["prepare_ms"] for t in prepared]))

    # Compare like-sized suffixes. A full prompt cache hit has zero new rows.
    # Keep all slides in the aggregate, including legacy reports with no sizes.
    groups = {}
    for turn in warm:
        timing = turn["server"]
        total, cached = timing.get("input_tokens"), timing.get("cached_prefix_tokens")
        if total is None or cached is None:
            groups = None
            break
        groups.setdefault(int(total - cached), []).append(turn)
    by_rows = None if groups is None else [
        dict(rows=rows, preparation=preparation(group), **language(group))
        for rows, group in sorted(groups.items())]
    wall = [t["wall_ms"] for t in warm]
    period = [t["interreply_ms"] for t in warm]
    return dict(**language(warm), **stats(wall),
                over_200_ms=sum(ms > 200 for ms in wall),
                including_startup=dict(turns=len(turns), over_200_ms=sum(t["wall_ms"] > 200 for t in turns)),
                interreply={**stats(period), "over_200_ms": sum(ms > 200 for ms in period)},
                completed_hz=round(1000 / float(np.mean(period)), 3),
                actual_gap=stats([t["gap_ms"] for t in warm]),
                prepared_slides=sum(t["prepared_tokens"] > 0 for t in warm),
                prepare=stats([t["prepare_ms"] for t in warm]),
                prefill_by_rows=by_rows,
                prefill_with_preparation=prefill_stats([
                    t["server"]["prefill_ms"] + t["prepare_ms"] for t in warm]),
                decode=stats([t["server"]["decode_ms"] for t in warm]),
                vision=stats([t["server"]["vision_ms"] for t in warm]),
                transport_and_queue=stats([
                    t["wall_ms"] - t["encode_ms"] - t["server"]["server_total_ms"] for t in warm]))


def trace_prefill(backend, dense, gdn):
    """Observe lazy projection calls only inside synchronous language prefill."""
    trace_mlp = getattr(dense, "_prefill_mlp", None) in MLP_LAYOUTS
    trace_down = trace_mlp or getattr(dense, "_prefill_down", None) in DOWN_LAYOUTS
    trace_full = getattr(gdn, "_FULL_K32", False)
    trace_right = getattr(gdn, "_RIGHT_V", None) is not None
    trace_joint = getattr(gdn, "_JOINT", None) is not None

    def counted(kernel, counts, label):
        def call(*args, **kwargs):
            result = kernel(*args, **kwargs)
            key = label(kwargs)
            if key is not None:
                counts[key] = counts.get(key, 0) + 1
            return result
        return call

    def gate(name):
        def label(kwargs):
            threads = kwargs["threadgroup"][0]
            layout = name
            if name == "strip":
                layout = f"strip{dict(kwargs['template'])['STRIP']}"
            if name in ("depth", "rolling"):
                template = dict(kwargs["template"])
                shape = template["BLOCK_ROWS"], template["BLOCK_COLS"]
                layout = ({"depth": {(1, 1): "depth32", (1, 2): "paired", (2, 2): "square"},
                           "rolling": {(1, 1): "depth32_rolling", (2, 2): "rolling_square"}}[name][shape])
            return f"{layout}/{threads}"
        return label

    def projection(k):
        def label(kwargs):
            template = dict(kwargs["template"])
            if template["K"] == k and template["N"] == 4096:
                return f"normal/{kwargs['threadgroup'][0]}"
            return None
        return label

    def factory(build, counts, name):
        def create(*args, **kwargs):
            kernel = build(*args, **kwargs)
            key = name(*args, **kwargs)
            return counted(kernel, counts, lambda _: key)
        return create

    def front(shared=False, *, raw_v=False):
        return ("shared" if shared else "direct") + ("_raw_v" if raw_v else "")

    class TracedBackend(backend):
        prefill_calls = None

        def _prefill_chunks(self, ids, embeddings, positions, cache, start, stop, need_hidden, image):
            args = ids, embeddings, positions, cache, start, stop, need_hidden, image
            if self.prefill_calls is None:
                return super()._prefill_chunks(*args)
            gates, fronts, tails, outputs = {}, {}, {}, {}
            # The service serializes model work on a dedicated thread. Restore
            # the original callables before decoding or background preparation.
            with ExitStack() as stack:
                for attr, name in (("_gate", "normal"), ("_gate_pipeline", "pipeline"),
                                   ("_depth_gate", "depth"), ("_rolling_depth32", "rolling"),
                                   ("_shared_depth64", "depth64_shared"), ("_strided_gate", "strided"),
                                   ("_dual_gate", "dual32"),
                                   ("_reverse_gate", "rolling_reverse"), ("_packed_gate", "packed_square"),
                                   ("_packed_reverse_gate", "packed_reverse"), ("_rect_gate", "rectangular")):
                    wrapped = counted(getattr(dense, attr), gates, gate(name))
                    stack.enter_context(patch.object(dense, attr, wrapped))
                for attr, label in (("_linear", projection(4096)), ("_output_fixed", gate("fixed")),
                                    ("_output_depth32", gate("depth32")), ("_output_rolling", gate("rolling"))):
                    wrapped = counted(getattr(dense, attr), outputs, label)
                    stack.enter_context(patch.object(dense, attr, wrapped))
                if trace_down:
                    downs = {}
                    if trace_mlp and dense._prefill_mlp in ROW_LAYOUTS + SLAB_LAYOUTS:
                        if dense._prefill_mlp in SLAB_LAYOUTS:
                            pair = dense._slab_gates, dense._slab_down
                        else:
                            pair = dense._row_gates, dense._row_down
                        for kernels, counts in ((pair[0], gates), (pair[1], downs)):
                            wrapped = {name: counted(kernel, counts, gate(name)) for name, kernel in kernels.items()}
                            stack.enter_context(patch.dict(kernels, wrapped))
                    elif trace_mlp:
                        wrapped = {name: counted(kernel, gates, gate(name))
                                   for name, kernel in dense._transpose_gates.items()}
                        stack.enter_context(patch.dict(dense._transpose_gates, wrapped))
                        down = counted(dense._transpose_down, downs, gate("transpose"))
                        stack.enter_context(patch.object(dense, "_transpose_down", down))
                    for attr, label in (("_linear", projection(12288)), ("_down_fixed", gate("fixed")),
                                        ("_down_rolling", gate("depth32_rolling")), ("_down_strip", gate("strip"))):
                        wrapped = counted(getattr(dense, attr), downs, label)
                        stack.enter_context(patch.object(dense, attr, wrapped))
                if trace_full:
                    full = {}
                    wrapped = factory(gdn._full_z_kernel, full, lambda stage: stage)
                    stack.enter_context(patch.object(gdn, "_full_z_kernel", wrapped))
                if trace_joint:
                    joint = {}
                    build = gdn._joint_z_kernel
                    if trace_full:
                        # Only the Z projection can use K32 in this path.
                        build = factory(build, full, lambda mode, depth: "right" if depth else None)
                    wrapped = factory(build, joint, lambda mode, depth: mode)
                    stack.enter_context(patch.object(gdn, "_joint_z_kernel", wrapped))
                if trace_right:
                    right = {}
                    wrapped = factory(gdn._right_z_kernel, right, lambda mode, depth: mode)
                    stack.enter_context(patch.object(gdn, "_right_z_kernel", wrapped))
                for attr, counts, name in (
                    ("_coupled_projection", fronts, front),
                    ("_coupled_projection_k32", fronts, lambda *, raw_v=False: "k32_raw_v" if raw_v else "k32"),
                    ("_finish_recurrence", tails, lambda mode: "direct" if mode == "1" else mode),
                ):
                    wrapped = factory(getattr(gdn, attr), counts, name)
                    stack.enter_context(patch.object(gdn, attr, wrapped))
                result = super()._prefill_chunks(*args)
            calls = dict(rows=stop - start, gate=gates, output=outputs, split_front=fronts, split_tail=tails)
            if trace_joint:
                calls["joint"] = joint
            if trace_right:
                calls["right_v"] = right
                if trace_full and right:
                    full["right"] = full.get("right", 0) + sum(right.values())
            if trace_full:
                calls["full_k32"] = full
            if trace_down:
                calls["down"] = downs
            self.prefill_calls.append(calls)
            return result

    return TracedBackend


def run_session(args, settings, prompt, images, backend_module, create_app, serve):
    """Keep the model on the server's dedicated worker. Only CPU data escapes."""
    from lumine2_client.model.client import ModelClient

    verify = backend_module._verify_draft
    blocks, captures = [], []

    def record(rows, *pos, **kw):
        blocks.append(rows)
        return verify(rows, *pos, **kw)

    trace = getattr(args, "trace_prefill", False)

    class RecordingBackend(backend_module.AppleBackend):
        def generate(self, *pos, **kw):
            blocks.clear()
            if trace:
                self.prefill_calls = []
                try:
                    reply = super().generate(*pos, **kw)
                    calls = self.prefill_calls
                finally:
                    self.prefill_calls = None
            else:
                reply = super().generate(*pos, **kw)
                calls = None
            captures.append((tuple(self._recent_replies[-1]), tuple(blocks), calls))
            return reply

    def factory():
        import mlx.core as mx

        mx.set_cache_limit(4 << 30)
        if trace:
            from sash import apple_dense, apple_gdn
            traced = trace_prefill(RecordingBackend, apple_dense, apple_gdn)
            return traced(args.model_path, **settings)
        return RecordingBackend(args.model_path, **settings)

    options = {"prepare_next_frame": True} if args.prepare_next_frame else {}
    app = create_app(backend_factory=factory, history_frames=settings["history_frames"], **options)
    with patch.object(backend_module, "_verify_draft", record), serve(app, startup_timeout=240) as url:
        with ModelClient(url + "/v1/chat/completions", "Lumine2", direct=True, frame_timeout=240) as client:
            with redirect_stdout(io.StringIO()):
                config = client.check_server_config()
            if not client.raw_frames or client.mode != "instant" or config["action_window_frames"] != 2:
                raise RuntimeError("Expected two-frame Instant mode over the JPEG transport")
            client.reset(system=prompt)
            before = gpu_sample() if getattr(args, "gpu_accounting", False) else None
            samples = measure(client, prompt, images, args.gap_ms)
            accounting = gpu_interval(before, gpu_sample()) if before is not None else None
    return samples, captures, config["runtime"], accounting


def replay(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    requested = requested_prefill()
    root = args.root.resolve()
    sys.path[:0] = [str(root / path) for path in ("server", "client", "tests/lan")]
    sys.path.append(str(Path(__file__).resolve().parent))
    import cv2
    import mlx.core as mx
    import numpy as np
    from benchmark_apple_replay import score_digest
    from lumine2_client.cli import build_system_prompt, load_prompt
    from sash import apple_backend
    from sash.apple_server import create_app
    from support import serve

    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in ("sash", "lumine2_client", "support") and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError(f"Loaded {name} outside the selected checkout")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("This benchmark requires Metal")
    game = "genshin_impact_cn"
    config = json.loads((root / "client/config.json").read_text(encoding="utf-8"))
    with redirect_stdout(io.StringIO()):
        prompt = build_system_prompt(load_prompt(game, "instant"), config["games"][game]["instruction"], 0)
    settings = dict(history_frames=2, max_len=8192, seed=args.seed, draft_tokens=16,
                    prefill_chunk=1024, action_temperature=1.0, action_top_p=0.99)
    images = []
    for index in range(args.offset, args.offset + args.frames):
        image = cv2.imread(str(args.frames_dir / f"{index:03}.png"))
        if image is None or image.shape != (720, 1280, 3):
            raise ValueError(f"Expected a 1280 x 720 PNG at frame {index}")
        images.append(image)
    samples, captures, runtime, accounting = run_session(args, settings, prompt, images, apple_backend, create_app, serve)
    turns = []
    for index, (sample, capture) in enumerate(zip(samples, captures, strict=True), args.offset):
        jpeg, reply, slices, timing = sample
        tokens, blocks, calls = capture
        server = timing["server"]
        turns.append(dict(index=index, jpeg=sha256(jpeg).hexdigest(), reply=sha256(reply.encode()).hexdigest(),
                          tokens=sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
                          slices=sha256(json.dumps(slices, separators=(",", ":")).encode()).hexdigest(),
                          logits=score_digest(blocks), scores=sum(r.size for r in blocks),
                          prepared_tokens=server.get("prepared_tokens", 0), prepare_ms=server.get("prepare_ms", 0),
                          **timing))
        if calls is not None:
            turns[-1]["prefill_calls"] = calls
    summary = summarize(turns)
    if getattr(args, "require_joint", False):
        if runtime.get("packed_prefill") is not True:
            raise ValueError("Packed recurrent weights were unavailable during joint verification")
        summary["joint_panels"] = check_joint(turns, joint_request(requested), requested.get("full_k32", False))
    if getattr(args, "require_mlp", False):
        summary["mlp_panels"] = check_mlp(turns, mlp_request(requested))
    if getattr(args, "trace_prefill", False):
        summary["trace_prefill"] = True
    if getattr(args, "gpu_accounting", False):
        summary["gpu_accounting"] = accounting
    return dict(settings=settings, prompt=sha256(prompt.encode()).hexdigest(), mlx=mx.__version__,
                mlx_vlm=version("mlx-vlm"), model_config=sha256((args.model_path / "config.json").read_bytes()).hexdigest(),
                runtime=runtime, requested_prefill=requested, gap_ms=args.gap_ms,
                prepare_next_frame=args.prepare_next_frame,
                summary=summary, turns=turns)


def check(report, reference):
    if __package__:
        from .benchmark_apple_replay import compare
    else:
        from benchmark_apple_replay import compare

    if "gap_ms" in reference and report["gap_ms"] != reference["gap_ms"]:
        raise SystemExit("Different configured gaps")
    for actual, expected in zip(report["turns"], reference["turns"]):
        if "gap_ms" in reference and actual["reply"] != expected["reply"]:
            raise SystemExit(f"Mismatch at frame {actual['index']} in HTTP reply")
        if actual["scores"] != expected["scores"]:
            raise SystemExit(f"Mismatch at frame {actual['index']} in score count")
    compare(report, reference)


if __name__ == "__main__":
    args = arguments()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    report = replay(args)
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps(report, indent=2), file=output)
    print(json.dumps(report["summary"]))
    if reference is not None:
        check(report, reference)
