"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
from pathlib import Path

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import (
    ACTION_FPS, DEFAULT_FRAME_HEIGHT, FRAME_HEIGHTS, OBS_FPS, frame_dimensions,
)
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    parser.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--no-frame-log", action="store_true",
                        help="Omit screenshot data from the execution log. Actions and timing are still recorded.")
    parser.add_argument("--server-url", help="Lumine server URL, overrides MODEL_API_URL and MODEL_BASE_URL")
    parser.add_argument("--check-server", metavar="IMAGE", type=Path,
                        help="Run one inference using this image and print the parsed action. No game input.")
    parser.add_argument("--jpeg-quality", type=int, default=95, metavar="1-100",
                        help="JPEG quality for observations (default: %(default)s)")
    parser.add_argument("--frame-height", type=int, choices=FRAME_HEIGHTS, default=DEFAULT_FRAME_HEIGHT,
                        help="Height of the 16:9 JPEG observation in pixels (default: %(default)s)")
    parser.add_argument("--capture-after-action", action="store_true",
                        help="Wait for the action to finish, then send a fresh frame. Useful for slow inference.")
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    args = parser.parse_args(argv)
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def _system_prompt(args, client, config):
    template = load_prompt(args.game, client.mode)
    return build_system_prompt(template, args.instruction, config.get("reasoning_history_rounds"))


def _check_server(args):
    import cv2
    import numpy as np
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import process_frame

    image = cv2.imdecode(np.frombuffer(args.check_server.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {args.check_server}")
    jpeg = process_frame(image, args.jpeg_quality, frame_height=args.frame_height)
    with make_model_client(args.server_url) as client:
        prompt = _system_prompt(args, client, client.check_server_config())
        client.reset(system=prompt)
        raw = client.complete_frame(jpeg, {"role": "system", "content": prompt}, observation_index=0)
        _, action = parse_output(raw)
        elapsed = client.last_request_timing
        latency_ms = (elapsed["response_received_monotonic"] - elapsed["request_started_monotonic"]) * 1000
        width, height = frame_dimensions(args.frame_height)
        print(f"Sent a {width} x {height} JPEG. Received {len(action)} action slices in {latency_ms:.0f} ms. "
              "Game input disabled.", flush=True)
        print(action, flush=True)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    if args.check_server is not None:
        return _check_server(args)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.env.game_env import GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client(args.server_url) as client:
            server_config = stop.call(client.check_server_config, log_path=save_path)
            system_prompt = _system_prompt(args, client, server_config)
            model = InterruptibleModel(client, stop, system=system_prompt)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()
            if args.process_name:
                print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
            else:
                print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
            stop.wait(args.start_delay)
            game = GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                  monitor_index=args.monitor_index, stop_event=stop.event,
                                  process_name=args.process_name)
            try:
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt)
            finally:
                game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
