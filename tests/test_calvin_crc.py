"""Exercise NPZ recovery with synthetic episodes, without training or editing CALVIN."""

from contextlib import redirect_stderr
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import call, patch
from zipfile import BadZipFile

import numpy as np

from experiments.contact_flow.data import read_state
from experiments.datasets import calvin
from experiments.datasets.frame_gate import FrameReadGate
from experiments.depth_state_scratch import train


class ResumeTest(unittest.TestCase):
    def test_only_recognized_reader_changes_preserve_existing_runs(self):
        current = train.sha256_file(calvin.__file__)
        self.assertEqual(train.reader_identity(current, None), current)
        for saved in (train.OLD_READER_SHA256, train.MOVED_READER_SHA256):
            previous = {"options": {"code": {"data.py": saved}}}
            self.assertEqual(train.reader_identity(current, previous), saved)
            self.assertEqual(train.reader_identity("new", previous), "new")
        unknown = {"options": {"code": {"data.py": "unknown"}}}
        self.assertEqual(train.reader_identity(current, unknown), current)


class FrameRetryTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "episode_0000001.npz"
        self.images = {key: np.arange(24, dtype=np.uint8) + i * 32
                       for i, key in enumerate(calvin.VISUAL_KEYS)}
        np.savez(self.path, **self.images, robot_obs=np.arange(15), scene_obs=np.arange(24))
        self.good = self.path.read_bytes()
        # Flip one payload bit without changing the ZIP headers or member CRC.
        offset = self.good.index(self.images["depth_static"].tobytes())
        self.bad = self.good[:offset] + bytes([self.good[offset] ^ 1]) + self.good[offset + 1:]
        ds = self.ds = calvin.TrainingDataset.__new__(calvin.TrainingDataset)
        ds.file_prefix = root
        ds.condition_encoder = None
        ds.frame_gate = FrameReadGate(2)
        ds.crc_log, ds.crc_log_lock = root / "crc.jsonl", Lock()
        ds.stage, ds.epoch = "second", 12
        self.enterContext(redirect_stderr(StringIO()))
        self.sleep = self.enterContext(patch.object(calvin, "sleep"))
        # Exercise the Windows retry schedule on all CI platforms.
        self.enterContext(patch.object(calvin, "CRC_RETRY_DELAYS", (0,) + calvin.CRC_BACKOFF_SECONDS + (None,)))

    def records(self):
        return [json.loads(row) for row in self.ds.crc_log.read_text(encoding="utf-8").splitlines()]

    def test_normal_read_uses_no_unbuffered_io(self):
        with patch.object(calvin, "read_uncached") as direct:
            images = self.ds._load_image_frame(1)
        direct.assert_not_called()
        self.sleep.assert_not_called()
        self.assertFalse(self.ds.crc_log.exists())
        for name, image in self.images.items():
            np.testing.assert_array_equal(images[name], image)

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows ReadFile")
    def test_real_windows_bypass_of_bad_cached_copy(self):
        load = np.load

        def inject_bad_cache(source, **kwargs):
            return load(BytesIO(self.bad) if source == self.path else source, **kwargs)

        with patch.object(calvin.np, "load", side_effect=inject_bad_cache):
            images = self.ds._load_image_frame(1)
        np.testing.assert_array_equal(images["depth_static"], self.images["depth_static"])
        self.sleep.assert_not_called()
        self.assertEqual(self.records()[0]["retry_delay_seconds"], 0)
        self.assertEqual(self.path.read_bytes(), self.good)

    def test_retry_after_bad_uncached_copy(self):
        self.path.write_bytes(self.bad)
        self.ds.current_index = 1
        self.ds.condition_encoder = lambda static, gripper, robot: (static, robot)
        with patch.object(calvin, "read_uncached", side_effect=[self.bad, self.good]) as direct:
            self.ds._load_image_frame(1)
        self.assertEqual(direct.call_args_list, [call(self.path)] * 2)
        self.sleep.assert_called_once_with(3)
        np.testing.assert_array_equal(self.ds.current_frame[1], np.arange(15))
        self.assertEqual([row["read_mode"] for row in self.records()], ["normal", "uncached"])

    def test_persistent_crc_is_never_accepted(self):
        self.path.write_bytes(self.bad)
        with patch.object(calvin, "read_uncached", return_value=self.bad) as direct:
            with self.assertRaisesRegex(BadZipFile, "Bad CRC-32"):
                self.ds._load_image_frame(1)
        self.assertEqual(direct.call_count, 11)
        self.assertEqual(self.sleep.call_args_list, [call(s) for s in (3, 3, 3, 10, 30, 60, 60, 60, 60, 60)])
        rows = self.records()
        self.assertEqual([row["count"] for row in rows], list(range(1, 13)))
        self.assertTrue(rows[-1]["retries_exhausted"])
        self.assertEqual(rows[-1]["npz_path"], str(self.path))

    def test_unsupported_unbuffered_io_retries_normally_after_delay(self):
        self.path.write_bytes(self.bad)
        self.sleep.side_effect = lambda _: self.path.write_bytes(self.good)
        with patch.object(calvin, "read_uncached", side_effect=OSError("unsupported")) as direct:
            self.ds._load_image_frame(1)
        direct.assert_called_once_with(self.path)
        self.sleep.assert_called_once_with(3)
        self.assertEqual(len(self.records()), 1)

    def test_state_callback_also_uses_recovered_archive(self):
        corrupted = bytearray(self.good)
        corrupted[corrupted.index(np.arange(24).tobytes())] ^= 1
        self.path.write_bytes(corrupted)
        with patch.object(calvin, "read_uncached", return_value=self.good) as direct:
            robot, objects = self.ds.read_frame_with_retry(1, read_state)
        direct.assert_called_once_with(self.path)
        np.testing.assert_array_equal(robot, np.arange(15))
        np.testing.assert_array_equal(objects, np.arange(6, 24).reshape(3, 6)[:, :3])
        self.sleep.assert_not_called()

    def test_no_windows_api_on_other_platforms(self):
        self.path.write_bytes(self.bad)
        self.sleep.side_effect = lambda _: self.path.write_bytes(self.good)
        with patch.object(calvin, "CRC_RETRY_DELAYS", calvin.CRC_BACKOFF_SECONDS + (None,)), \
                patch.object(calvin, "read_uncached") as direct:
            self.ds._load_image_frame(1)
        direct.assert_not_called()
        self.sleep.assert_called_once_with(3)

    def test_non_crc_failure_propagates(self):
        with patch.object(calvin.np, "load", side_effect=BadZipFile("missing header")), \
                patch.object(calvin, "read_uncached") as direct:
            with self.assertRaisesRegex(BadZipFile, "missing header"):
                self.ds._load_image_frame(1)
        direct.assert_not_called()
        self.sleep.assert_not_called()
        self.assertFalse(self.ds.crc_log.exists())


if __name__ == "__main__":
    unittest.main()
