"""Coordinate NPZ reads for one CALVIN dataset shared by DataLoader workers."""

from contextlib import contextmanager
from multiprocessing import Condition, RawArray, RawValue


class FrameReadGate:
    def __init__(self, frame_count):
        # Create these in the parent, before Windows spawns the loader workers.
        # All flags and counters are protected by the same condition.
        self._changed = Condition()
        self._in_use = RawArray("b", frame_count)
        self._readers = RawValue("i", 0)
        self._pending = RawValue("i", 0)
        self._retrying = RawValue("b", False)

    @contextmanager
    def reading(self, frame_idx):
        """Run ordinary reads concurrently. On CRC, promote this read to exclusive access."""
        idx = int(frame_idx)
        with self._changed:
            self._changed.wait_for(lambda: not self._pending.value and not self._in_use[idx])
            self._in_use[idx] = True
            self._readers.value += 1

        pending = exclusive = False

        def pause_others():
            nonlocal pending, exclusive
            if exclusive:
                return
            with self._changed:
                # Register the failure and leave the reader count atomically.
                # Two simultaneous failures must not wait for one another to finish reading.
                self._pending.value += 1
                self._readers.value -= 1
                pending = True
                self._changed.wait_for(lambda: not self._readers.value and not self._retrying.value)
                self._retrying.value = True
                exclusive = True

        try:
            # No condition lock is held during I/O, logging or retry delays.
            yield pause_others
        finally:
            with self._changed:
                self._in_use[idx] = False
                if exclusive:
                    self._retrying.value = False
                if pending:
                    self._pending.value -= 1
                else:
                    self._readers.value -= 1
                self._changed.notify_all()
