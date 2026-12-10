"""Bounded SASH history for precomputed Apple vision features."""

from collections import deque
from dataclasses import dataclass

from sash.special_tokens import IM_END, THOUGHT_START


@dataclass(frozen=True)
class _Turn:
    observation: object
    reply: str
    observation_index: int | None


class AppleHistory:
    """Own feature references for a single serialized model session."""

    def __init__(self, history_frames: int, reasoning_history_rounds: int = 0,
                 *, history_trim: int = 1, episode_trim: int = 1):
        if history_frames < 1 or reasoning_history_rounds < 0:
            raise ValueError("history_frames must be positive and reasoning_history_rounds nonnegative")
        self.history_frames = history_frames
        self.reasoning_history_rounds = reasoning_history_rounds
        if not 1 <= history_trim <= max(1, history_frames - 1):
            raise ValueError("history_trim must fit the completed action window")
        self.history_trim = history_trim
        if not 1 <= episode_trim <= max(1, reasoning_history_rounds):
            raise ValueError("episode_trim must fit the episodic window")
        # Evicting several episodes at once lets more thoughts resume from the
        # cached episodic prefix before the recurrent state must be rebuilt.
        self.episode_trim = episode_trim
        # The next observation occupies one position in the action window.
        self._actions: deque[_Turn] = deque(maxlen=history_frames - 1)
        self._episodes: deque[_Turn] = deque(maxlen=reasoning_history_rounds)
        self.reset()

    def reset(self):
        self._actions.clear()
        self._episodes.clear()
        self._system = None
        self._steps_since_thought = 0

    def _select_system(self, system: str):
        if system != self._system:
            self.reset()
            self._system = system

    def entries(self, system: str) -> list[tuple[object, str]]:
        self._select_system(system)
        return [(turn.observation, turn.reply) for turn in (*self._episodes, *self._actions)]

    def append(self, system: str, observation, reply: str, observation_index: int | None = None):
        """Commit only a reply that has passed model output validation."""
        self._select_system(system)
        turn = _Turn(observation, reply.removesuffix(IM_END), observation_index)
        if turn.reply.startswith(THOUGHT_START):
            if self.episode_trim > 1 and len(self._episodes) == self._episodes.maxlen:
                for _ in range(self.episode_trim):
                    self._episodes.popleft()
            self._episodes.append(turn)
            self._actions.clear()
            self._steps_since_thought = 0
        else:
            # A larger trim trades older frames for more turns with a reusable
            # language prefix. Single-frame sliding is handled by the deque.
            if self.history_trim > 1 and len(self._actions) == self._actions.maxlen:
                for _ in range(self.history_trim):
                    self._actions.popleft()
            self._actions.append(turn)
            self._steps_since_thought += 1

    def should_force_thought(self, interval: int) -> bool:
        return interval > 0 and self._steps_since_thought >= interval - 1

    def drop_oldest(self) -> bool:
        """Free one feature set under token pressure, protecting episodes first."""
        queue = self._actions or self._episodes
        if not queue:
            return False
        queue.popleft()
        return True

    def snapshot(self, system: str) -> dict:
        """Return the episodic prefix used for inference, with Windows log references."""
        self._select_system(system)
        return {
            "reasoning_history_rounds": self.reasoning_history_rounds,
            "action_window_frames": self.history_frames,
            "action_frames_before_current": len(self._actions),
            "history": [
                [{"role": "user", "observation_index": turn.observation_index,
                  "content": [{"type": "image_ref", "turn": index}]},
                 {"role": "assistant", "content": turn.reply}]
                for index, turn in enumerate(self._episodes)
            ],
        }
