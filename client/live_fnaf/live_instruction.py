"""Change the Lumine2 task while the upstream loop keeps running (client at 5c02a77).

Upstream builds the system prompt once per run. SASH starts a fresh context by
itself when the system prompt of a request differs from the previous one, so it
is enough to send the new prompt with the next frame: no pause, no /reset.
Every change therefore erases the model's memory of previous frames.
"""
from contextlib import contextmanager
from pathlib import Path
import threading

MAX_CHARS = 2000


def normalize(text):
    """Collapse whitespace: a stray newline must not erase the model's memory."""
    text = " ".join(text.split())
    if not text:
        raise ValueError("Instruction is empty")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Instruction is longer than {MAX_CHARS} characters")
    return text


class LiveInstruction:
    """Current task and its revision. Written by a navigator, read per request."""
    def __init__(self, text):
        self._lock = threading.Lock()
        self._value = normalize(text), 0

    def get(self):
        with self._lock:
            return self._value

    def set(self, text):
        """Return True if the task really changed."""
        text = normalize(text)
        with self._lock:
            old, revision = self._value
            if text == old:
                return False
            self._value = text, revision + 1
            return True


class InstructionFile:
    """Poll a UTF-8 text file. Writers should replace it atomically (os.replace)."""
    def __init__(self, path, live):
        self.path, self.live = Path(path), live
        self._seen = None
        self.error = None

    def poll(self):
        """Return True on a change. A missing or bad file keeps the current task."""
        try:
            stat = self.path.stat()
            seen = stat.st_mtime_ns, stat.st_size, stat.st_ino
            if seen == self._seen:
                return False
            with self.path.open("rb") as source:
                raw = source.read(4 * MAX_CHARS + 4)     # UTF-8 needs at most 4 bytes, plus a BOM
            changed = self.live.set(raw.decode("utf-8-sig"))
        except OSError as exc:                  # not there yet or being replaced: try again
            self.error = type(exc).__name__
            return False
        except ValueError as exc:               # includes UnicodeDecodeError
            self._seen, self.error = seen, str(exc)
            return False
        self._seen, self.error = seen, None
        return changed


@contextmanager
def installed(live, cli, inference, on_applied=lambda revision, observation: None):
    """Substitute the current task into every request of one upstream run.

    Step log rows get `live_instruction` and `live_instruction_revision`: what
    was really sent. Upstream's own `instruction` field keeps the starting task.
    `on_applied` runs in the inference thread after the first answered request.
    """
    build, infer = cli.build_system_prompt, inference.infer_action
    source, applied = [], [None]

    def capture(template, instruction, history_rounds=None):
        source[:] = [(template, history_rounds)]
        return build(template, instruction, history_rounds)

    def infer_live(model_client, frame, instruction, system_message, observation_index, *args, **kwargs):
        text, revision = live.get()     # one snapshot for the whole request
        template, rounds = source[0]
        message = dict(system_message, content=build(template, text, rounds))
        thought, action, record = infer(model_client, frame, text, message, observation_index, *args, **kwargs)
        record.update(live_instruction=text, live_instruction_revision=revision)
        answered = "error" not in record or record.get("error_phase") not in {"preprocess", "request"}
        if answered and applied[0] != revision:
            applied[0] = revision
            on_applied(revision, observation_index)
        return thought, action, record

    cli.build_system_prompt, inference.infer_action = capture, infer_live
    try:
        yield
    finally:
        cli.build_system_prompt, inference.infer_action = build, infer
