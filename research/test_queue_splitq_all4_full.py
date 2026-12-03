"""CPU-only scheduling tests. All artifacts go to a temporary stage."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import queue_splitq_all4_full as queue


class SplitQQueueTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stage = Path(stack.enter_context(TemporaryDirectory()))
        locks = self.stage / "locks"
        locks.mkdir()
        self.controller = stack.enter_context((self.stage / "controller.lock").open("a"))
        self.handles = {}
        self.lock_checks = []
        self.launches = []
        self.running = {}
        self.max_concurrent = 0
        self.fail_once = set()
        self.clear_gpus = {2, 3}
        self.sleeps = 0
        self.on_sleep = lambda: None

        def acquire(handle):
            gpu = int(Path(handle.name).stem.split("-")[1])
            self.lock_checks.append(handle)
            if gpu in self.handles and not self.handles[gpu].closed:
                return False
            self.handles[gpu] = handle
            return True

        def smi(gpu, query):
            if query == "--query-compute-apps=pid":
                return "" if gpu in self.clear_gpus else "5001"
            self.assertEqual(query, "--query-gpu=memory.free")
            return "23900"

        def sleep(_seconds):
            self.sleeps += 1
            self.assertLess(self.sleeps, 150, "The scheduler made no progress")
            self.on_sleep()

        for module, name, replacement in (
            (queue, "STAGE", self.stage),
            (queue, "LOCKS", locks),
            (queue, "lock", acquire),
            (queue, "nvidia", smi),
            (queue.time, "sleep", sleep),
            (queue.subprocess, "Popen", self.launch),
        ):
            stack.enter_context(patch.object(module, name, replacement))
        stack.enter_context(patch.object(queue.subprocess, "run", side_effect=AssertionError(
            "A synchronous child would serialize all GPUs")))

    def launch(self, cmd, *, env, pass_fds, **_kwargs):
        test = self
        part = cmd[cmd.index("--part") + 1]
        output = Path(cmd[cmd.index("--output") + 1])
        gpu = int(env["CUDA_VISIBLE_DEVICES"])
        handle = self.handles[gpu]
        self.assertIn(gpu, self.clear_gpus)
        self.assertNotIn(gpu, self.running)
        self.assertNotIn(part, self.running.values())
        self.assertFalse(handle.closed)
        self.assertEqual(set(pass_fds), {handle.fileno(), self.controller.fileno()})
        self.running[gpu] = part
        self.launches.append((part, gpu, output))
        self.max_concurrent = max(self.max_concurrent, len(self.running))
        returncode = 1 if part in self.fail_once else 0
        self.fail_once.discard(part)

        class FakeProcess:
            # No real OS process or CUDA call; complete after multiple queue polls.
            pid = 8000 + len(test.launches)

            def __init__(self):
                self.poll_count = 0
                self.returncode = None

            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                test.assertFalse(handle.closed, "GPU lock was released while a process was running")
                test.assertFalse((output.parent / "process.json").exists())
                self.poll_count += 1
                if self.poll_count < 3:
                    return None
                self.returncode = returncode
                del test.running[gpu]
                output.mkdir(exist_ok=False)
                if self.returncode == 0:
                    queue.save(output / "partition.json", {"part": part})
                else:
                    queue.save(output / "attempt-failure.json", {"part": part,"kind": "OutOfMemoryError"})
                return self.returncode

        return FakeProcess()

    def check_locks_released(self):
        self.assertFalse(self.running)
        self.assertTrue(self.lock_checks)
        for handle in self.lock_checks:
            self.assertTrue(handle.closed, f"Open lock remained for {handle.name}")
        self.assertFalse(self.controller.closed)

    def test_two_clear_gpus_start_together_and_leave_busy_gpus_untouched(self):
        # The first scheduling cycle can only start after this CPU-created priority marker.
        report = self.stage / "other-priority.json"

        def complete_priority():
            if not report.exists():
                self.assertFalse(self.launches)
                queue.save(report, {"complete": True})

        self.on_sleep = complete_priority
        queue.queue([report], set(), self.controller)
        self.assertEqual(self.max_concurrent, 2)
        self.assertEqual({gpu for _, gpu, _ in self.launches}, self.clear_gpus)
        self.assertEqual(Counter(p for p, _, _ in self.launches), Counter(queue.PARTS))
        for part in queue.PARTS:
            self.assertIsNotNone(queue.completed(part))
        self.check_locks_released()

    def test_failed_shard_survives_other_shards_and_requires_explicit_retry(self):
        failed = queue.PARTS[0]
        self.fail_once.add(failed)
        with self.assertRaisesRegex(RuntimeError, failed):
            queue.queue([], set(), self.controller)
        self.assertEqual(Counter(p for p, _, _ in self.launches), Counter(queue.PARTS))
        self.assertIsNone(queue.completed(failed))
        self.assertTrue(all(queue.completed(p) for p in queue.PARTS if p != failed))
        original, = queue.attempts(failed)
        failure = original / "results" / "attempt-failure.json"
        self.assertEqual(queue.read(failure)["kind"], "OutOfMemoryError")
        self.check_locks_released()

        with self.assertRaisesRegex(RuntimeError, failed):
            queue.queue([], set(), self.controller)
        self.assertEqual(len(self.launches), len(queue.PARTS), "Restart retried an unresolved failure")
        queue.queue([], {failed}, self.controller)
        self.assertEqual([p for p, _, _ in self.launches[len(queue.PARTS):]], [failed])
        self.assertEqual(len(queue.attempts(failed)), 2)
        self.assertNotEqual(queue.completed(failed).parent, original)
        self.assertTrue(failure.is_file())
        self.assertTrue(all(queue.completed(p) for p in queue.PARTS))
        self.check_locks_released()


if __name__ == "__main__":
    unittest.main()
