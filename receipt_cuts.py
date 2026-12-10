import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from receipt_case import equal
from receipt_checks import batch, request
from siltwake import Store


SCRIPT = Path(__file__).resolve()


def child(directory, stop):
    events = []
    points = {os.fsync, os.replace, os.rename}
    if hasattr(os, 'fdatasync'):
        points.add(os.fdatasync)

    def trace(frame, event, operation):
        if event == 'c_return' and operation in points:
            events.append(operation.__name__)
            if len(events) == stop:
                os.kill(os.getpid(), signal.SIGKILL)

    with Store(directory) as store:
        sys.setprofile(trace)
        try:
            revision = store.apply_once(request(129), batch(129))
        finally:
            sys.setprofile(None)
        equal(revision, 129)
    print(json.dumps(events))


def recover(directory):
    with Store(directory) as store:
        snap = store.snapshot()
        if snap.revision == 128:
            equal(snap.scan(), ((b'k', b'128'),))
            equal(store.apply_once(request(1), batch(1)), 1)
            equal(store.apply({b'k': b'plain'}), 129)
            equal(store.apply_once(request(129), batch(129)), 130)
        elif snap.revision == 129:
            equal(snap.scan(), ((b'k', b'129'),))
            equal(store.apply_once(request(129), batch(129)), 129)
            equal(store.apply_once(request(1), batch(1)), 130)
        else:
            raise AssertionError(f'unexpected recovered revision {snap.revision}')
        return snap.revision


def invoke(directory, stop):
    args = [sys.executable, '-B', str(SCRIPT), 'child', str(directory), str(stop)]
    return subprocess.run(args, stdout=subprocess.PIPE, text=True, timeout=90)


def exercise(root):
    base = root / 'base'
    base.mkdir()
    with Store(base) as store:
        for i in range(1, 129):
            equal(store.apply_once(request(i), batch(i)), i)
        store.install_checkpoint(store.plan_checkpoint())
    completed = shutil.copytree(base, root / 'complete')
    sample = invoke(completed, 0)
    sample.check_returncode()
    events = json.loads(sample.stdout)
    print(json.dumps({'observed_calls': events, 'completed_reopened': recover(completed)}), flush=True)
    for cut, name in enumerate(events, 1):
        with TemporaryDirectory(dir=root) as case:
            directory = shutil.copytree(base, Path(case) / 'data')
            stopped = invoke(directory, cut)
            equal(stopped.returncode, -signal.SIGKILL)
            print(json.dumps({'cut': cut, 'after': name, 'exit': stopped.returncode, 'reopened': recover(directory)}), flush=True)
    if not events:
        print('No Python-visible persistence calls in this operation. This run provides no interrupted-commit coverage.', file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'child':
        child(Path(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 1:
        with TemporaryDirectory(prefix='receipt-cuts-') as temporary:
            exercise(Path(temporary))
    else:
        raise SystemExit('run without arguments')
