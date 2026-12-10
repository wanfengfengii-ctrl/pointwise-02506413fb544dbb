from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import interrupted_import, overlapping_checkpoint
from siltwake import Busy, CorruptImage, IMAGE_NAME, StaleCheckpoint, Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="siltwake-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_batch_isolation_binary_range_and_reopen(self):
        with Store(self.root) as store:
            self.assertEqual(store.snapshot().revision, 0)
            self.assertEqual(store.apply({b"\xff": b"high", b"a": b"first", b"a\0": b"", b"\0": b"low"}), 1)
            old = store.snapshot()
            receipt = store.prepare({b"a": b"second", b"a\0": None, b"b": b"new"})
            self.assertEqual(store.snapshot().revision, 1)
            self.assertEqual(store.snapshot().scan(b"a", b"\xff"), ((b"a", b"first"), (b"a\0", b"")))
            self.assertEqual(store.commit(receipt), 2)
            self.assertEqual(store.snapshot().scan(b"a", b"\xff"), ((b"a", b"second"), (b"b", b"new")))
        self.assertEqual(old.get(b"a"), b"first")
        self.assertEqual(old.get(b"a\0"), b"")
        with Store(self.root) as store:
            snapshot = store.snapshot()
            self.assertEqual(snapshot.revision, 2)
            self.assertIsNone(snapshot.get(b"a\0"))
            self.assertEqual(snapshot.scan(), ((b"\0", b"low"), (b"a", b"second"), (b"b", b"new"), (b"\xff", b"high")))

    def test_lease_abort_and_stale_checkpoint(self):
        image = self.root / IMAGE_NAME
        with Store(self.root) as store:
            store.apply({b"key": b"kept"})
            plan = store.plan_checkpoint()
            committed_image = image.read_bytes()
            receipt = store.prepare({b"key": b"aborted"})
            self.assertGreater(image.stat().st_size, len(committed_image))
            with self.assertRaises(Busy):
                Store(self.root)
            with self.assertRaises(Busy):
                store.apply({b"another": b"value"})
            with self.assertRaises(Busy):
                store.install_checkpoint(plan)
            store.abort(receipt)
            self.assertEqual(image.read_bytes(), committed_image)
            with self.assertRaises(ValueError):
                store.commit(receipt)
            installed = store.install_checkpoint(plan)
            self.assertEqual(installed.checkpoint_revision, 1)
            self.assertEqual(installed.retained_journal_bytes, 0)
            with self.assertRaises(StaleCheckpoint):
                store.install_checkpoint(plan)
        with Store(self.root) as store:
            self.assertEqual(store.snapshot().get(b"key"), b"kept")
            with self.assertRaises(StaleCheckpoint):
                store.install_checkpoint(plan)

    def test_live_state_bound_and_input_validation(self):
        with Store(self.root) as store:
            for invalid in ({}, {b"": b"value"}, {b"x" * 256: b"value"}, {b"key": b"x" * 4097}):
                with self.subTest(invalid=invalid.keys()):
                    with self.assertRaises(ValueError):
                        store.apply(invalid)
            self.assertEqual(store.snapshot().revision, 0)
            large_value = b"x" * 4096
            store.apply({number.to_bytes(4, "big"): large_value for number in range(255)})
            last_key = (255).to_bytes(4, "big")
            self.assertEqual(store.apply({last_key: b"y" * 1024}), 2)
            with self.assertRaisesRegex(ValueError, "live state"):
                store.apply({b"extra": b""})
            self.assertEqual(store.snapshot().revision, 2)
            self.assertIsNone(store.snapshot().get(b"extra"))
            store.install_checkpoint(store.plan_checkpoint())
        with Store(self.root) as store:
            self.assertEqual(len(store.snapshot().scan()), 256)
            self.assertEqual(store.snapshot().get(last_key), b"y" * 1024)
            self.assertEqual(store.apply({last_key: None, b"extra": b""}), 3)
            self.assertEqual(store.snapshot().get(b"extra"), b"")

    def _committed_images(self):
        source = self.root / "source"
        source.mkdir()
        image = source / IMAGE_NAME
        with Store(source) as store:
            initial = image.read_bytes()
            store.apply({b"left": b"one", b"right": b"stable"})
            first = image.read_bytes()
            store.apply({b"left": b"two", b"right": None, b"extra": b"partial"})
            second = image.read_bytes()
        return initial, first, second

    def test_short_header_payload_and_seal_recover_committed_prefix(self):
        _, first, second = self._committed_images()
        trailing = second[len(first):]
        for name, length in (("header", 3), ("payload", 25), ("seal", len(trailing) - 1)):
            with self.subTest(part=name):
                case = self.root / name
                case.mkdir()
                image = case / IMAGE_NAME
                image.write_bytes(first + trailing[:length])
                with Store(case) as store:
                    snapshot = store.snapshot()
                    self.assertEqual(snapshot.revision, 1)
                    self.assertEqual(snapshot.scan(), ((b"left", b"one"), (b"right", b"stable")))
                    self.assertEqual(image.read_bytes(), first)
                    self.assertEqual(store.apply({b"left": b"reused"}), 2)
                with Store(case) as store:
                    self.assertEqual(store.snapshot().revision, 2)
                    self.assertEqual(store.snapshot().scan(), ((b"left", b"reused"), (b"right", b"stable")))

    def test_out_of_order_and_corrupt_complete_frames_are_rejected(self):
        initial, first, second = self._committed_images()
        first_batch = first[len(initial):]
        second_batch = second[len(first):]
        damaged_seal = second[:-1] + bytes([second[-1] ^ 1])
        damaged_payload = bytearray(second)
        damaged_payload[len(first) + 24] ^= 1
        fixtures = (
            ("reordered", initial + second_batch + first_batch, "revision"),
            ("seal", damaged_seal, "checksum or seal"),
            ("payload", bytes(damaged_payload), "checksum or seal"),
            ("checkpoint", initial[:-1], "missing sealed checkpoint"),
        )
        for name, content, message in fixtures:
            with self.subTest(image=name):
                case = self.root / name
                case.mkdir()
                image = case / IMAGE_NAME
                image.write_bytes(content)
                with self.assertRaisesRegex(CorruptImage, message):
                    Store(case)
                self.assertEqual(image.read_bytes(), content)

    def test_import_worker_exits_before_sealing(self):
        result = interrupted_import(self.root)
        self.assertEqual(result["writer_exit_code"], 0)
        self.assertEqual(result["prepared_revision"], 2)
        self.assertGreater(result["staged_bytes"], result["committed_bytes"])
        self.assertEqual(result["recovered_bytes"], result["committed_bytes"])
        self.assertEqual(result["reopened"], result["before"])
        self.assertEqual(result["reopened"], {"revision": 1, "rows": {"left": "committed", "right": "present"}})
        self.assertEqual(result["after_next_commit"], {"revision": 2, "rows": {"left": "next", "right": "present"}})

    def test_checkpoint_with_active_writer_and_reader(self):
        result = overlapping_checkpoint(self.root)
        installation = result["installation"]
        self.assertEqual(installation["checkpoint_revision"], 5)
        self.assertGreaterEqual(installation["head_revision"], 13)
        self.assertLessEqual(installation["head_revision"], 25)
        self.assertGreater(installation["retained_journal_bytes"], 0)
        self.assertLess(installation["after_bytes"], installation["before_bytes"])
        self.assertEqual(result["pinned"], {"revision": 5, "rows": {"left": "4", "obsolete": "held", "right": "4"}})
        reader = result["reader"]
        self.assertEqual(reader["crossing"], {"revision": 13, "rows": {"left": "12", "right": "12"}})
        self.assertGreaterEqual(reader["sample_count"], 5)
        self.assertEqual(reader["mismatches"], 0)
        self.assertIn(13, reader["observed_revisions"])
        self.assertIn(37, reader["observed_revisions"])
        self.assertEqual(result["reopened"], result["final"])
        self.assertEqual(result["reopened"], {"revision": 37, "rows": {"left": "36", "right": "36"}})


if __name__ == "__main__":
    unittest.main()
