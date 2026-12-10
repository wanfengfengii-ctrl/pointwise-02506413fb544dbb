from collections.abc import Mapping
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil
from struct import Struct
import threading
from types import MappingProxyType
from zlib import crc32


IMAGE_NAME = "image.sw"
HEADER = Struct(">4sB3sQII")
SEAL = Struct(">4sQI")
ROW = Struct(">II")
CHECKPOINT, BATCH = 0, 1
MAX_PAYLOAD = 1 << 20
MAX_KEY, MAX_VALUE = 255, 4096
MAX_REVISION = (1 << 64) - 1
TOMBSTONE = 0xFFFFFFFF
RESERVED = b"\0" * 3


class CorruptImage(ValueError):
    pass


class Busy(RuntimeError):
    pass


class StaleCheckpoint(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Snapshot:
    revision: int
    _data: Mapping[bytes, bytes]

    def get(self, key: bytes) -> bytes | None:
        return self._data.get(key)

    def scan(self, start: bytes = b"", stop: bytes | None = None) -> tuple[tuple[bytes, bytes], ...]:
        return tuple(
            (key, self._data[key])
            for key in sorted(self._data)
            if start <= key and (stop is None or key < stop)
        )


@dataclass(frozen=True, slots=True, eq=False)
class Prepared:
    revision: int


@dataclass(frozen=True, slots=True, eq=False)
class CheckpointPlan:
    revision: int
    _generation: object
    _offset: int
    _frame: bytes


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    checkpoint_revision: int
    head_revision: int
    retained_journal_bytes: int
    before_bytes: int
    after_bytes: int


def _seal(header, revision):
    return SEAL.pack(b"END1", revision, crc32(header))


def _encode(kind, revision, rows):
    payload = bytearray()
    for key, value in rows:
        if not isinstance(key, bytes) or not 1 <= len(key) <= MAX_KEY:
            raise ValueError("keys must be bytes of length 1 to 255")
        if value is None and kind == BATCH:
            continue
        if not isinstance(value, bytes) or len(value) > MAX_VALUE:
            raise ValueError("values must be bytes of length 0 to 4096")
    for key, value in sorted(rows, key=lambda row: row[0]):
        value_size = 0 if value is None else len(value)
        if len(payload) + ROW.size + len(key) + value_size > MAX_PAYLOAD:
            raise ValueError("frame payload exceeds 1 MiB")
        payload.extend(ROW.pack(len(key), TOMBSTONE if value is None else value_size))
        payload.extend(key)
        if value is not None:
            payload.extend(value)
    header = HEADER.pack(b"SWF1", kind, RESERVED, revision, len(payload), crc32(payload))
    return header + payload, _seal(header, revision)


def _read_frame(image):
    header = image.read(HEADER.size)
    if len(header) < HEADER.size:
        return None
    magic, kind, reserved, revision, length, checksum = HEADER.unpack(header)
    if magic != b"SWF1" or kind not in (CHECKPOINT, BATCH) or reserved != RESERVED:
        raise CorruptImage("invalid frame header")
    if length > MAX_PAYLOAD:
        raise CorruptImage("frame payload exceeds 1 MiB")
    payload = image.read(length)
    if len(payload) < length:
        return None
    seal = image.read(SEAL.size)
    if len(seal) < SEAL.size:
        return None
    if seal != _seal(header, revision) or crc32(payload) != checksum:
        raise CorruptImage("frame checksum or seal mismatch")
    return kind, revision, payload


def _decode(payload, kind):
    cursor = 0
    previous = b""
    while cursor < len(payload):
        if len(payload) - cursor < ROW.size:
            raise CorruptImage("short row header")
        key_size, value_size = ROW.unpack_from(payload, cursor)
        cursor += ROW.size
        deleted = value_size == TOMBSTONE and kind == BATCH
        if not 1 <= key_size <= MAX_KEY or (not deleted and value_size > MAX_VALUE):
            raise CorruptImage("invalid row length")
        key_end = cursor + key_size
        end = key_end if deleted else key_end + value_size
        if end > len(payload):
            raise CorruptImage("short row body")
        key = payload[cursor:key_end]
        if key <= previous:
            raise CorruptImage("rows must have distinct, increasing keys")
        yield key, None if deleted else payload[key_end:end]
        previous, cursor = key, end


def _apply(data, live_bytes, rows):
    for key, value in rows:
        previous = data.get(key)
        if previous is not None:
            live_bytes -= ROW.size + len(key) + len(previous)
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
            live_bytes += ROW.size + len(key) + len(value)
    return live_bytes


def _recover(image):
    first = _read_frame(image)
    if first is None or first[0] != CHECKPOINT:
        raise CorruptImage("missing sealed checkpoint")
    _, revision, payload = first
    data = dict(_decode(payload, CHECKPOINT))
    live_bytes = len(payload)
    end = image.tell()
    while (frame := _read_frame(image)) is not None:
        kind, candidate, payload = frame
        if kind != BATCH or candidate != revision + 1 or not payload:
            raise CorruptImage("invalid batch position, revision, or payload")
        live_bytes = _apply(data, live_bytes, _decode(payload, BATCH))
        if live_bytes > MAX_PAYLOAD:
            raise CorruptImage("live state exceeds 1 MiB")
        revision = candidate
        end = image.tell()
    return revision, data, live_bytes, end


def _sync(image):
    image.flush()
    os.fsync(image.fileno())


def _sync_directory(root):
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Store:
    def __init__(self, root: str | Path):
        self._root = Path(root)
        self._path = self._root / IMAGE_NAME
        self._next_path = self._root / ".image.next"
        self._mutex = threading.RLock()
        self._closed = False
        self._failed = False
        self._pending = None
        self._generation = object()
        self._image = None
        self._lease = (self._root / "writer.lock").open("a+b")
        try:
            try:
                fcntl.flock(self._lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Busy("data directory already has an open store") from error
            if not self._path.exists():
                body, seal = _encode(CHECKPOINT, 0, ())
                with self._next_path.open("wb") as initial:
                    initial.write(body)
                    initial.write(seal)
                    _sync(initial)
                os.replace(self._next_path, self._path)
                _sync_directory(self._root)
            self._image = self._path.open("r+b")
            self._revision, self._data, self._live_bytes, self._end = _recover(self._image)
            physical_end = self._image.seek(0, os.SEEK_END)
            if physical_end != self._end:
                self._image.truncate(self._end)
                _sync(self._image)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _check_open(self):
        if self._closed or self._failed:
            raise RuntimeError("store is closed or requires reopening")

    def _check_idle(self):
        self._check_open()
        if self._pending is not None:
            raise Busy("a batch is already prepared")

    def _check_receipt(self, receipt):
        self._check_open()
        if self._pending is None or self._pending[0] is not receipt:
            raise ValueError("receipt does not refer to the prepared batch")

    def close(self):
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            try:
                if self._image is not None:
                    self._image.close()
            finally:
                self._lease.close()

    def snapshot(self) -> Snapshot:
        with self._mutex:
            self._check_open()
            return Snapshot(self._revision, MappingProxyType(self._data))

    def prepare(self, changes: Mapping[bytes, bytes | None]) -> Prepared:
        with self._mutex:
            self._check_idle()
            rows = tuple(changes.items())
            if not rows or self._revision == MAX_REVISION:
                raise ValueError("batch is empty or revision space is exhausted")
            receipt = Prepared(self._revision + 1)
            body, seal = _encode(BATCH, receipt.revision, rows)
            updated = self._data.copy()
            live_bytes = _apply(updated, self._live_bytes, rows)
            if live_bytes > MAX_PAYLOAD:
                raise ValueError("live state exceeds 1 MiB")
            self._failed = True
            self._image.seek(self._end)
            self._image.write(body)
            _sync(self._image)
            self._pending = (receipt, updated, live_bytes, seal)
            self._failed = False
            return receipt

    def commit(self, receipt: Prepared) -> int:
        with self._mutex:
            self._check_receipt(receipt)
            _, updated, live_bytes, seal = self._pending
            self._failed = True
            self._image.seek(0, os.SEEK_END)
            self._image.write(seal)
            _sync(self._image)
            self._end = self._image.tell()
            self._data = updated
            self._live_bytes = live_bytes
            self._revision = receipt.revision
            self._pending = None
            self._failed = False
            return self._revision

    def abort(self, receipt: Prepared):
        with self._mutex:
            self._check_receipt(receipt)
            self._failed = True
            self._image.truncate(self._end)
            _sync(self._image)
            self._pending = None
            self._failed = False

    def apply(self, changes: Mapping[bytes, bytes | None]) -> int:
        with self._mutex:
            return self.commit(self.prepare(changes))

    def plan_checkpoint(self) -> CheckpointPlan:
        with self._mutex:
            self._check_open()
            revision = self._revision
            data = self._data
            generation = self._generation
            offset = self._end
        body, seal = _encode(CHECKPOINT, revision, tuple(data.items()))
        return CheckpointPlan(revision, generation, offset, body + seal)

    def install_checkpoint(self, plan: CheckpointPlan) -> CheckpointResult:
        with self._mutex:
            self._check_idle()
            if plan._generation is not self._generation:
                raise StaleCheckpoint("checkpoint plan belongs to a different image generation")
            previous_end = self._end
            self._failed = True
            with self._next_path.open("wb") as replacement:
                replacement.write(plan._frame)
                self._image.seek(plan._offset)
                shutil.copyfileobj(self._image, replacement, length=65536)
                _sync(replacement)
                next_end = replacement.tell()
            os.replace(self._next_path, self._path)
            _sync_directory(self._root)
            self._image.close()
            self._image = self._path.open("r+b")
            self._end = next_end
            self._generation = object()
            self._failed = False
            return CheckpointResult(
                checkpoint_revision=plan.revision,
                head_revision=self._revision,
                retained_journal_bytes=previous_end - plan._offset,
                before_bytes=previous_end,
                after_bytes=next_end,
            )
