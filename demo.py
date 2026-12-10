from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event

from siltwake import IMAGE_NAME, Store


WAIT_SECONDS = 15


def _view(snapshot):
    return {
        "revision": snapshot.revision,
        "rows": {key.decode("ascii"): value.decode("ascii") for key, value in snapshot.scan()},
    }


def _import_batch(root):
    with Store(root) as store:
        receipt = store.prepare({b"left": b"staged", b"right": None, b"pending": b"new"})
        print(json.dumps({"prepared_revision": receipt.revision}), flush=True)
        if sys.stdin.readline() == "commit\n":
            store.commit(receipt)


def interrupted_import(root):
    with Store(root) as store:
        store.apply({b"left": b"committed", b"right": b"present"})
        before = _view(store.snapshot())
    image = root / IMAGE_NAME
    committed_bytes = image.stat().st_size
    writer = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "import-batch", str(root)],
        input="",
        text=True,
        capture_output=True,
        check=True,
        timeout=WAIT_SECONDS,
    )
    staged_bytes = image.stat().st_size
    with Store(root) as store:
        recovered = _view(store.snapshot())
        recovered_bytes = image.stat().st_size
        store.apply({b"left": b"next"})
    with Store(root) as store:
        after_next_commit = _view(store.snapshot())
    return {
        "writer_exit_code": writer.returncode,
        "prepared_revision": json.loads(writer.stdout)["prepared_revision"],
        "before": before,
        "reopened": recovered,
        "committed_bytes": committed_bytes,
        "staged_bytes": staged_bytes,
        "recovered_bytes": recovered_bytes,
        "after_next_commit": after_next_commit,
    }


def _wait(event, description):
    if not event.wait(WAIT_SECONDS):
        raise TimeoutError(description)


def _pair(number):
    value = str(number).encode("ascii")
    return {b"left": value, b"right": value}


def overlapping_checkpoint(root):
    with Store(root) as store:
        store.apply({b"left": b"0", b"right": b"0", b"obsolete": b"held"})
        for number in range(1, 5):
            store.apply(_pair(number))
        pinned = store.snapshot()
        plan = store.plan_checkpoint()
        start = Barrier(3, timeout=WAIT_SECONDS)
        advanced = Event()
        ready = Event()
        installed = Event()
        observed_install = Event()
        done = Event()

        def write():
            try:
                start.wait()
                for number in range(5, 37):
                    changes = _pair(number)
                    if number == 5:
                        changes[b"obsolete"] = None
                    store.apply(changes)
                    if number == 12:
                        advanced.set()
                        _wait(ready, "reader did not pin a snapshot")
                    if number == 24:
                        _wait(observed_install, "reader did not observe the installation")
            finally:
                done.set()

        def read():
            start.wait()
            sample_count = 0
            mismatches = 0
            revisions = set()

            def observe(snapshot):
                nonlocal sample_count, mismatches
                expected = str(snapshot.revision - 1).encode("ascii")
                if snapshot.get(b"left") != expected or snapshot.get(b"right") != expected:
                    mismatches += 1
                revisions.add(snapshot.revision)
                sample_count += 1

            observe(store.snapshot())
            _wait(advanced, "writer did not advance beyond the plan")
            crossing = store.snapshot()
            observe(crossing)
            ready.set()
            while not installed.is_set():
                observe(crossing)
                observe(store.snapshot())
                installed.wait(0.002)
            observe(crossing)
            observe(store.snapshot())
            observed_install.set()
            _wait(done, "writer did not finish")
            observe(store.snapshot())
            return {
                "crossing": _view(crossing),
                "sample_count": sample_count,
                "mismatches": mismatches,
                "observed_revisions": sorted(revisions),
            }

        with ThreadPoolExecutor(max_workers=2) as pool:
            writer = pool.submit(write)
            reader = pool.submit(read)
            try:
                start.wait()
                _wait(ready, "reader did not reach the installation window")
                installation = store.install_checkpoint(plan)
            finally:
                installed.set()
            writer.result(timeout=WAIT_SECONDS)
            observations = reader.result(timeout=WAIT_SECONDS)
        final = _view(store.snapshot())
    with Store(root) as store:
        reopened = _view(store.snapshot())
    return {
        "pinned": _view(pinned),
        "reader": observations,
        "installation": asdict(installation),
        "final": final,
        "reopened": reopened,
    }


def main():
    with TemporaryDirectory(prefix="siltwake-demo-") as temporary:
        interrupted = Path(temporary) / "import"
        concurrent = Path(temporary) / "checkpoint"
        interrupted.mkdir()
        concurrent.mkdir()
        report = {
            "interruption": interrupted_import(interrupted),
            "concurrency": overlapping_checkpoint(concurrent),
        }
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "import-batch":
        _import_batch(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("usage: python3.11 -B demo.py")
