import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier

from siltwake import Store


EMPTY = bytes.fromhex('535746310000000000000000000000000000000000000000454e443100000000000000002b202cbf')
FIRST = bytes.fromhex('535746310100000000000000000000010000000ac3edca9f00000001000000016b41454e4431000000000000000187eba811')
REQUEST = bytes([1]) * 16
SCRIPT = Path(__file__).resolve()


def equal(actual, expected):
    if actual != expected:
        raise AssertionError(f'got {actual!r}, expected {expected!r}')


def old_samples(root):
    for name, tail, expected in [('partial', FIRST[:-1], (0, {})), ('committed', FIRST, (1, {b'k': b'A'}))]:
        directory = root / name
        directory.mkdir()
        (directory / 'image.sw').write_bytes(EMPTY + tail)
        with Store(directory) as store:
            snap = store.snapshot()
            observed = snap.revision, dict(snap.scan())
        equal(observed, expected)
        print('V1', name, observed, flush=True)


def send(store, mode):
    changes = {b'k': b'A'}
    if mode == 'numbered':
        return store.apply_once(REQUEST, changes)
    return store.apply(changes)


def service(directory, mode, gate):
    with Store(directory) as store:
        revision = send(store, mode)
        os.write(gate, b'!')
        os.close(gate)
        if sys.stdin.buffer.read(1) == b'R':
            print(revision, flush=True)


def lose_reply(directory, mode):
    ready, gate = os.pipe()
    try:
        with subprocess.Popen([sys.executable, '-B', str(SCRIPT), 'service', str(directory), mode, str(gate)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(gate,)) as child:
            os.close(gate)
            gate = None
            try:
                if not select.select([ready], [], [], 30)[0]:
                    raise TimeoutError('service did not reach the reply gate')
                equal(os.read(ready, 1), b'!')
                child.kill()
                reply, _ = child.communicate(timeout=30)
                equal(child.returncode, -signal.SIGKILL)
                equal(reply, b'')
                print(json.dumps({'exit': child.returncode, 'client_reply_bytes': len(reply)}), flush=True)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=30)
    finally:
        os.close(ready)
        if gate is not None:
            os.close(gate)


def wchar():
    try:
        lines = Path('/proc/self/io').read_text().splitlines()
    except FileNotFoundError:
        return None
    return int(next(line.split()[1] for line in lines if line.startswith('wchar:')))


def calibrate(root):
    with (root / 'meter-control').open('wb', buffering=0) as out:
        start = wchar()
        if start is None:
            return
        equal(out.write(b'known'), 5)
        equal(wchar() - start, 5)


def retry_group(store, mode):
    barrier = Barrier(17, timeout=30)

    def retry():
        barrier.wait()
        return send(store, mode)

    with ThreadPoolExecutor(max_workers=16) as pool:
        calls = [pool.submit(retry) for _ in range(16)]
        before = wchar()
        barrier.wait()
        replies = sorted(call.result(timeout=30) for call in calls)
        after = wchar()
    return replies, None if before is None else after - before


def view(store):
    snap = store.snapshot()
    return snap.revision, snap.get(b'k').decode('ascii')


def run(root, mode):
    old_samples(root)
    calibrate(root)
    directory = root / 'import'
    directory.mkdir()
    lose_reply(directory, mode)
    with Store(directory) as store:
        restored = view(store)
        equal(restored, (1, 'A'))
        plan = store.plan_checkpoint()
        equal(store.apply({b'k': b'B'}), 2)
        store.install_checkpoint(plan)
        store.install_checkpoint(store.plan_checkpoint())
        print(json.dumps({'reopened': restored, 'covered': view(store)}), flush=True)
    with Store(directory) as store:
        equal(view(store), (2, 'B'))
        replies, writes = retry_group(store, mode)
        observed = view(store)
    with Store(directory) as store:
        persisted = view(store)
    print(json.dumps({'mode': mode, 'replies': replies, 'head_and_value': observed, 'reopened': persisted, 'process_wchar_delta': writes}), flush=True)
    equal(persisted, observed)
    if mode == 'numbered':
        equal(replies, [1] * 16)
        equal(observed, (2, 'B'))
    else:
        equal(replies, list(range(3, 19)))
        equal(observed, (18, 'A'))


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == 'service':
        service(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif len(sys.argv) == 2 and sys.argv[1] in ('control', 'numbered'):
        with TemporaryDirectory(prefix='receipt-case-') as temporary:
            run(Path(temporary), sys.argv[1])
    else:
        raise SystemExit('use control or numbered')
