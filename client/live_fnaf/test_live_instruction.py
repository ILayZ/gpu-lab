"""Real upstream client, loop and HTTP; only the server and the game are fake."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from live_instruction import InstructionFile, LiveInstruction, MAX_CHARS, installed
from lumine2_client import cli, run
from lumine2_client.model import inference
from lumine2_client.model.client import ModelClient

TEMPLATE = "Objective: <instruction>\nRounds: <history_rounds>\nAgain: <instruction>"
REPLY = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"


def prompt(text):
    return cli.build_system_prompt(TEMPLATE, text, 15)


class FakeServer:
    """Follows pinned SASH: a changed system prompt starts a fresh context."""
    def __init__(self):
        self.prompts, self.contexts, self.resets, self.fail = [], [], 0, set()
        self.on_request = lambda index: None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"] or 0))
                if self.path.endswith("/reset"):
                    outer.resets += 1
                    return self.reply(200, {})
                system = json.loads(body)["messages"][0]["content"]
                index = len(outer.prompts)
                same = index and outer.prompts[-1] == system
                outer.prompts.append(system)
                outer.contexts.append(outer.contexts[-1] + 1 if same else 1)
                outer.on_request(index)
                if index in outer.fail:
                    return self.reply(503, {})
                self.reply(200, {"choices": [{"message": {"content": REPLY}}],
                                 "reasoning_context": {"history": []}})

            def reply(self, status, value):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1/chat/completions"

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(2)


class FakeGame:
    action_duration = .001

    def __init__(self):
        self.stop_event, self.active_keys = threading.Event(), set()
        self.resets = self.steps = self.releases = 0

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def _wait(self, seconds): time.sleep(seconds)
    def reset(self): self.resets += 1
    def observe(self): return np.zeros((36, 64, 3), np.uint8), {}
    def _execute_no_op_action(self): self.releases += 1

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        self.steps += 1
        on_batch_complete()


class Loop(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        self.game, self.applied = FakeGame(), []

    def play(self, live, steps=6):
        out = io.StringIO()
        args = SimpleNamespace(instruction=live.get()[0], max_steps=steps, action_profile=None,
                               handoff_release_keys=frozenset({"w"}))
        with ModelClient(self.server.url, "m") as client:
            client.server_reasoning = True
            with installed(live, cli, inference, lambda *event: self.applied.append(event)):
                run.run_loop(self.game, client, args, out, system_prompt=prompt(args.instruction))
        return [json.loads(row) for row in out.getvalue().splitlines()]

    def test_change_reaches_the_next_request_without_stopping(self):
        live = LiveInstruction("go to the red door")
        self.server.on_request = lambda i: i == 2 and live.set("turn left at the blue steps")
        rows = self.play(live)
        old, new = prompt("go to the red door"), prompt("turn left at the blue steps")
        self.assertEqual(self.server.prompts, [old] * 3 + [new] * 3)
        self.assertEqual(self.server.contexts, [1, 2, 3, 1, 2, 3])
        self.assertEqual((self.server.resets, self.game.resets, self.game.steps), (1, 1, 6))
        self.assertEqual(self.game.releases, 1)     # only the final one
        self.assertEqual(self.applied, [(0, 0), (1, 3)])
        self.assertEqual([r["live_instruction_revision"] for r in rows], [0, 0, 0, 1, 1, 1])
        self.assertEqual(rows[3]["live_instruction"], "turn left at the blue steps")
        self.assertEqual(rows[3]["system_message"]["content"], new)

    def test_without_a_change_prompt_and_memory_stay(self):
        live = LiveInstruction("go to the red door")
        self.server.on_request = lambda i: live.set("  go to the\nred door ")
        self.play(live)
        self.assertEqual(set(self.server.prompts), {prompt("go to the red door")})
        self.assertEqual(self.server.contexts, [1, 2, 3, 4, 5, 6])
        self.assertEqual(self.applied, [(0, 0)])

    def test_failed_request_is_not_reported_as_applied(self):
        live = LiveInstruction("one")
        self.server.fail = {2}
        self.server.on_request = lambda i: i == 1 and live.set("two")
        self.play(live)
        self.assertEqual(self.server.prompts[2:], [prompt("two")] * 4)
        self.assertEqual(self.applied, [(0, 0), (1, 3)])

    def test_upstream_is_restored_after_an_error(self):
        before = cli.build_system_prompt, inference.infer_action
        with self.assertRaises(RuntimeError):
            with installed(LiveInstruction("x"), cli, inference):
                raise RuntimeError
        self.assertEqual((cli.build_system_prompt, inference.infer_action), before)


class File(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "task.txt"
        self.live = LiveInstruction("start")
        self.source = InstructionFile(self.path, self.live)

    def write(self, data):
        temp = self.path.with_suffix(".tmp")
        temp.write_bytes(data)
        os.replace(temp, self.path)

    def test_edits_and_unchanged_file(self):
        self.assertFalse(self.source.poll())        # not there yet
        self.write("\ufeffиди к лестнице\r\n".encode())
        self.assertTrue(self.source.poll())
        self.assertFalse(self.source.poll())
        self.assertEqual(self.live.get(), ("иди к лестнице", 1))
        self.assertIsNone(self.source.error)

    def test_bad_file_keeps_the_task(self):
        for data in (b"", b" \n", b"\xff\xfe\x00", b"a" * (MAX_CHARS + 1), b"a" * 100_000):
            self.write(data)
            self.assertFalse(self.source.poll())
            self.assertTrue(self.source.error)
            self.assertEqual(self.live.get(), ("start", 0))
        self.write(b"next")
        self.assertTrue(self.source.poll())
        self.assertEqual(self.live.get(), ("next", 1))


if __name__ == "__main__":
    unittest.main()
