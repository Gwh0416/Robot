"""Exercise the shared training read gate without loading CALVIN or CUDA."""

import multiprocessing as mp
import unittest
from queue import Empty
from zipfile import BadZipFile

from experiments.datasets.frame_gate import FrameReadGate


def read_once(gate, index, ready, events):
    ready.set()
    with gate.reading(index):
        events.put(index)


def retry(gate, index, barrier, events, release):
    with gate.reading(index) as pause_others:
        barrier.wait(timeout=15)
        pause_others()
        events.put(index)
        if not release.wait(timeout=15):
            raise TimeoutError("Retry was never released")


class FrameGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = FrameReadGate(8)
        self.events = mp.Queue()
        self.addCleanup(self.events.close)

    def start(self, target, *args):
        worker = mp.Process(target=target, args=(self.gate, *args))
        worker.start()
        self.addCleanup(self.finish, worker)

    def finish(self, worker):
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
            self.fail("Read gate did not release a worker")
        self.assertEqual(worker.exitcode, 0)

    def reader(self, index):
        ready = mp.Event()
        self.start(read_once, index, ready, self.events)
        self.assertTrue(ready.wait(timeout=15))

    def test_only_same_file_waits_normally(self):
        with self.gate.reading(0):
            self.reader(0)
            self.reader(1)
            self.assertEqual(self.events.get(timeout=5), 1)
            with self.assertRaises(Empty):
                self.events.get(timeout=.15)
        self.assertEqual(self.events.get(timeout=5), 0)

    def test_two_crc_failures_hold_other_reads_until_both_finish(self):
        barrier = mp.Barrier(2)
        release = [mp.Event(), mp.Event()]
        for idx in (0, 1):
            self.start(retry, idx, barrier, self.events, release[idx])
        first = self.events.get(timeout=20)
        self.reader(2)
        with self.assertRaises(Empty):
            self.events.get(timeout=.15)
        release[first].set()
        second = self.events.get(timeout=5)
        self.assertEqual(second, 1 - first)
        with self.assertRaises(Empty):
            self.events.get(timeout=.15)
        release[second].set()
        self.assertEqual(self.events.get(timeout=5), 2)

    def test_error_during_retry_releases_waiter(self):
        with self.assertRaises(BadZipFile):
            with self.gate.reading(1) as pause_others:
                pause_others()
                self.reader(1)
                raise BadZipFile("Failed after all retries")
        self.assertEqual(self.events.get(timeout=5), 1)


if __name__ == "__main__":
    unittest.main()
