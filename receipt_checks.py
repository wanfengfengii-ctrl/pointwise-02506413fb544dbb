from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from zlib import crc32

import siltwake


def request(number):
    return number.to_bytes(16, 'big')


def batch(number):
    return {b'k': str(number).encode(), b'unused': None}


def full_v1():
    rows = bytearray()
    for i in range(256):
        rows.extend(pack('>II', 4, 4084))
        rows.extend(i.to_bytes(4, 'big'))
        rows.extend(b'x' * 4084)
    header = pack('>4sB3xQII', b'SWF1', 0, 7, len(rows), crc32(rows))
    return header + rows + pack('>4sQI', b'END1', 7, crc32(header))


class ReceiptChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='receipt-check-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_window(self):
        with siltwake.Store(self.root) as store:
            for i in range(1, 129):
                self.assertEqual(store.apply_once(request(i), batch(i)), i)
            reverse = dict(reversed(list(batch(1).items())))
            self.assertEqual(store.apply_once(request(1), reverse), 1)
            for other in ({b'k': b'1', b'unused': b''}, {b'k': b'1'}, batch(2)):
                with self.assertRaises(siltwake.RequestConflict):
                    store.apply_once(request(1), other)
            for bad_id, changes in [(request(129), {}), (request(129), {b'': b'x'}), (b'short', batch(129))]:
                with self.assertRaises(ValueError):
                    store.apply_once(bad_id, changes)
            pending = store.prepare({b'k': b'pending'})
            try:
                with self.assertRaises(siltwake.Busy):
                    store.apply_once(request(1), reverse)
                with self.assertRaises(siltwake.Busy):
                    store.apply_once(request(129), batch(129))
            finally:
                store.abort(pending)
            self.assertEqual(store.apply({b'k': b'plain'}), 129)
            self.assertEqual(store.apply_once(request(1), reverse), 1)
            self.assertEqual(store.snapshot().get(b'k'), b'plain')
            plan = store.plan_checkpoint()
            self.assertEqual(store.apply_once(request(129), batch(129)), 130)
            store.install_checkpoint(plan)
        with siltwake.Store(self.root) as store:
            self.assertEqual(store.apply_once(request(129), batch(129)), 130)
            self.assertEqual(store.apply_once(request(2), batch(2)), 2)
            self.assertEqual(store.apply_once(request(1), reverse), 131)
            self.assertEqual(store.snapshot().scan(), ((b'k', b'1'),))

    def test_full_legacy_image(self):
        raw = full_v1()
        self.assertEqual(len(raw) - 40, 1048576)
        (self.root / 'image.sw').write_bytes(raw)
        original = bytes(4)
        replacement = b'\xff' * 4
        changes = {original: b'y' * 4084}
        with siltwake.Store(self.root) as store:
            self.assertEqual(store.apply_once(request(9), changes), 8)
            self.assertEqual(store.apply({original: None, replacement: b'z' * 4084}), 9)
            store.install_checkpoint(store.plan_checkpoint())
        with siltwake.Store(self.root) as store:
            self.assertEqual(store.apply_once(request(9), changes), 8)
            snap = store.snapshot()
            self.assertEqual(snap.revision, 9)
            self.assertIsNone(snap.get(original))
            self.assertEqual(snap.get(replacement), b'z' * 4084)
            self.assertEqual(len(snap.scan()), 256)

    def test_race_across_checkpoint(self):
        changes = {b'left': b'new', b'right': b'new'}
        old_rows = ((b'left', b'old'), (b'right', b'old'))
        new_rows = tuple(changes.items())
        with siltwake.Store(self.root) as store:
            store.apply(dict(old_rows))
            pinned = store.snapshot()
            plan = store.plan_checkpoint()
            start = Barrier(18, timeout=30)
            done = Event()

            def submit():
                start.wait()
                return store.apply_once(request(4), changes)

            def read():
                start.wait()
                while True:
                    snap = store.snapshot()
                    self.assertIn((snap.revision, snap.scan()), [(1, old_rows), (2, new_rows)])
                    if done.wait(0.001):
                        break
                self.assertEqual(store.snapshot().scan(), new_rows)

            with ThreadPoolExecutor(max_workers=17) as pool:
                reader = pool.submit(read)
                writers = [pool.submit(submit) for _ in range(16)]
                try:
                    start.wait()
                    self.assertEqual([w.result(timeout=30) for w in writers], [2] * 16)
                    store.install_checkpoint(plan)
                    self.assertEqual(pinned.scan(), old_rows)
                finally:
                    done.set()
                reader.result(timeout=30)
        with siltwake.Store(self.root) as store:
            self.assertEqual(store.apply_once(request(4), changes), 2)
            self.assertEqual(store.snapshot().scan(), new_rows)
