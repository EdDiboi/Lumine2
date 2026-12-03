"""Stop-aware wrapper around the model client: Ctrl+F12 abandons pending calls."""


class InterruptibleModel:
    def __init__(self, client, stop, *, system=None):
        self.client = client
        self.stop = stop
        self.system = system
        self.was_reset = False

    def reset(self):
        if not self.was_reset:
            self.reset_context()

    def reset_context(self):
        """Explicit recovery must bypass the startup reset deduplication."""
        if self.was_reset and self.client.raw_frames:
            previous = self.client.server_config
            current = self.stop.call(self.client.check_server_config)
            for key in ("transport", "reasoning", "reasoning_history_rounds"):
                if previous.get(key) != current.get(key):
                    raise RuntimeError("Server mode changed. Restart the client to load its new prompt.")
        self.stop.call(self.client.reset, system=self.system)
        self.was_reset = True

    @property
    def mode(self):
        return self.client.mode

    @property
    def raw_frames(self):
        return self.client.raw_frames

    @property
    def last_reasoning_context(self):
        return self.client.last_reasoning_context

    @property
    def last_request_timing(self):
        return getattr(self.client, "last_request_timing", None)

    def complete(self, messages, **kwargs):
        return self.stop.call(self.client.complete, messages, **kwargs)

    def complete_frame(self, jpeg, system_message, *, observation_index):
        return self.stop.call(self.client.complete_frame, jpeg, system_message,
                              observation_index=observation_index)
