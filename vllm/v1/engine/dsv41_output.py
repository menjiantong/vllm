# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checked output replay for a single frontend on a trusted eight-node network.

Both ends must opt in. Digests catch transfer corruption but do not authenticate
peers. Only the original frontend may reconnect to an engine's pending queue.
"""

import asyncio
import contextlib
import json
import os
import socket
import struct
import threading
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path

import msgspec

_record_counts = {}


def record(stage, engine, sequence, **details):
    key = (stage, engine)
    count = _record_counts.get(key, 0)
    _record_counts[key] = count + 1
    if count >= 12:
        return
    root = os.environ.get("VERL_DSV41_TP1_AUDIT_DIR")
    if root is None:
        return
    directory = Path(root)
    target = (
        directory
        / f"transport-{stage}-engine{engine}-seq{sequence}-pid{os.getpid()}.json"
    )
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            dict(
                stage=stage,
                engine=engine,
                sequence=sequence,
                pid=os.getpid(),
                occurrence=count + 1,
                **details,
            )
        )
        + "\n"
    )
    temp.replace(target)


REQUEST = struct.Struct("!8sIQ")
HEADER = struct.Struct("!8sIQQ32s")
MAGIC = b"DSVOUT03"
MAX_BYTES = 64 << 20
MAX_RECORDS = 2048


def protected(data):
    return data + sha256(data).digest()


def verified(data):
    raw, check = data[:-32], data[-32:]
    if sha256(raw).digest() != check:
        raise ValueError("Invalid stream header digest")
    return raw


def protect_utility(frames):
    """Keep replicas in one ZMQ message so the RPC executes only once."""
    data = protected(msgspec.msgpack.encode([bytes(f) for f in frames]))
    # Separate short messages across transport segments.
    block = struct.pack("!Q", len(data)) + data
    return block.ljust(8192, b"\0") * 3


def recover_utility(frames, engine, *, kind="utility"):
    if len(frames) != 1:
        raise ValueError("Invalid utility frame count")
    data = bytes(frames[0])
    size, rem = divmod(len(data), 3)
    if rem or size < 8192:
        raise ValueError("Invalid utility message size")
    valid = []
    for start in range(0, len(data), size):
        length = struct.unpack_from("!Q", data, start)[0]
        if not 32 < length <= size - 8:
            continue
        try:
            valid.append(verified(data[start + 8 : start + 8 + length]))
        except ValueError:
            continue
    if not valid or any(piece != valid[0] for piece in valid):
        raise ValueError("No consistent verified utility frame")
    if len(valid) < 3:
        record(f"{kind}-repaired", engine, os.urandom(8).hex(), copies=len(valid))
    decoded = msgspec.msgpack.decode(valid[0], type=list[bytes])
    if (f"{kind}-first", engine) not in _record_counts:
        record(f"{kind}-first", engine, 0, copies=len(valid))
    return [bytearray(f) for f in decoded]


def recover_add(frames, engine):
    """Return one verified ADD to the existing decoder, or fail before dispatch."""
    try:
        return recover_utility(frames, engine, kind="add")
    except (ValueError, msgspec.DecodeError) as exc:
        raise ValueError("DSV41_ADD_INTEGRITY_FAILURE") from exc


def exact(conn, n):
    result = bytearray()
    while len(result) < n:
        piece = conn.recv(n - len(result))
        if not piece:
            raise EOFError("Stream peer closed")
        result.extend(piece)
    return bytes(result)


def location(engine):
    hosts = os.environ["DSV41_OUTPUT_HOSTS"].split()
    dp = int(os.environ["DSV41_OUTPUT_DP"])
    if len(hosts) != 8 or len(set(hosts)) != 8 or dp != 128 or not 0 <= engine < dp:
        raise ValueError("Unexpected engine topology")
    path = (
        Path(os.environ["TP1_ATTEMPT"]) / "replay-endpoints" / f"engine-{engine}.json"
    )
    return (
        hosts[engine // (dp // len(hosts))],
        hosts[0],
        path,
    )


class Producer:
    def __init__(self, engine):
        self.engine = engine
        host, self.frontend, path = location(engine)
        self.pending = OrderedDict()
        self.pending_bytes = 0
        self.next_seq = 0
        self.condition = threading.Condition()
        self.sock = socket.socket()
        self.sock.bind((host, 0))
        self.sock.listen(4)
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.sock.getsockname()))
        temp.replace(path)
        threading.Thread(
            target=self.serve, name="EngineCore output stream", daemon=True
        ).start()

    def publish(self, encoder, verifier, outputs, seq):
        frames = [bytes(frame) for frame in encoder.encode(outputs)]
        local = verifier.decode([bytearray(frame) for frame in frames])
        if local.engine_index != self.engine or any(
            x.request_id != y.request_id or x.new_token_ids != y.new_token_ids
            for x, y in zip(outputs.outputs, local.outputs, strict=True)
        ):
            raise ValueError("Local EngineCore output round trip differs")
        body = msgspec.msgpack.encode(frames)
        size = len(body)
        if not 0 < size <= MAX_BYTES:
            raise ValueError(f"Unexpected output size {size}")
        fingerprint = sha256(body).digest()
        packet = (
            protected(HEADER.pack(MAGIC, self.engine, seq, size, fingerprint)) + body
        )
        with self.condition:
            if seq != self.next_seq:
                raise ValueError(f"Sender sequence discontinuity on DP{self.engine}")
            self.condition.wait_for(
                lambda: (
                    len(self.pending) < MAX_RECORDS
                    and self.pending_bytes + size <= MAX_BYTES
                )
            )
            self.pending[seq] = (packet, size)
            self.pending_bytes += size
            self.next_seq += 1
            self.condition.notify_all()
        if seq == 0:
            record(
                "sender-first",
                self.engine,
                seq,
                digest=fingerprint.hex(),
                rows=len(outputs.outputs),
            )

    def reply(self, seq):
        with self.condition:
            if seq > self.next_seq or (seq < self.next_seq and seq not in self.pending):
                raise ValueError(
                    f"Requested unavailable sequence {seq} on DP{self.engine}"
                )
            while self.pending and next(iter(self.pending)) < seq:
                _, (_, size) = self.pending.popitem(last=False)
                self.pending_bytes -= size
            self.condition.notify_all()
            self.condition.wait_for(lambda: seq in self.pending, timeout=2)
            if seq in self.pending:
                return self.pending[seq][0]
        return protected(HEADER.pack(MAGIC, self.engine, seq, 0, sha256(b"").digest()))

    def serve(self):
        while True:
            conn, peer = self.sock.accept()
            with conn:
                if peer[0] != self.frontend:
                    continue
                conn.settimeout(30)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    while True:
                        magic, dp, seq = REQUEST.unpack(
                            verified(exact(conn, REQUEST.size + 32))
                        )
                        if (magic, dp) != (MAGIC, self.engine):
                            raise ValueError("Request addressed to wrong engine")
                        conn.sendall(self.reply(seq))
                except (OSError, EOFError, ValueError):
                    continue


async def receive_record(reader, engine, seq):
    data = await reader.readexactly(HEADER.size + 32)
    magic, dp, serial, size, expected = HEADER.unpack(verified(data))
    if (magic, dp, serial) != (MAGIC, engine, seq) or size > MAX_BYTES:
        raise ValueError("Output stream identity, sequence or length mismatch")
    body = await reader.readexactly(size)
    if sha256(body).digest() != expected:
        raise ValueError("Output body digest mismatch")
    if size == 0:
        return None
    frames = msgspec.msgpack.decode(body, type=list[bytes])
    if not frames:
        raise ValueError("Empty frame list in engine output")
    return frames, expected


class Receiver:
    def __init__(self, decoder):
        self.decoder = decoder
        self.queue = asyncio.Queue(maxsize=256)
        self.tasks = []

    async def consume(self, engine):
        ip, _, path = location(engine)
        while not path.exists():
            await asyncio.sleep(0.2)
        host, port = json.loads(path.read_bytes())
        if host != ip:
            raise ValueError("Unexpected producer address")
        seq = 0
        failures = 0
        while True:
            writer = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port), 8
                )
                while True:
                    writer.write(protected(REQUEST.pack(MAGIC, engine, seq)))
                    await writer.drain()
                    msg = await asyncio.wait_for(
                        receive_record(reader, engine, seq), 20
                    )
                    if msg is None:
                        continue
                    frames, fingerprint = msg
                    result = self.decoder.decode([bytearray(frame) for frame in frames])
                    if result.engine_index != engine:
                        raise ValueError("Decoded output has wrong engine index")
                    await self.queue.put(result)
                    if seq == 0:
                        record(
                            "receiver-first",
                            engine,
                            seq,
                            digest=fingerprint.hex(),
                            rows=len(result.outputs),
                        )
                    if failures:
                        record(
                            "receiver-recovered",
                            engine,
                            seq,
                            retries=failures,
                            digest=fingerprint.hex(),
                        )
                        failures = 0
                    seq += 1
            except (OSError, EOFError, ValueError, TimeoutError) as exc:
                failures += 1
                record(
                    "receiver-reconnect", engine, seq, error=repr(exc), attempt=failures
                )
                if failures >= 8:
                    raise RuntimeError(
                        f"Failed to recover DP{engine} sequence {seq}"
                    ) from exc
            finally:
                if writer is not None:
                    writer.close()
                    with contextlib.suppress(OSError):
                        await writer.wait_closed()
            await asyncio.sleep(min(0.05 * failures, 0.5))

    async def control(self, output_socket, validate_alive):
        while True:
            frames = await output_socket.recv_multipart(copy=False)
            validate_alive(frames)
            # Reconfiguration events still arrive over ZMQ.
            await self.queue.put(
                self.decoder.decode([bytearray(f.buffer) for f in frames])
            )

    async def guarded(self, coro):
        try:
            await coro
        except Exception as exc:
            await self.queue.put(exc)

    def start(self, output_socket, validate_alive):
        self.tasks = [
            asyncio.create_task(self.guarded(self.consume(i)))
            for i in range(int(os.environ["DSV41_OUTPUT_DP"]))
        ]
        self.tasks.append(
            asyncio.create_task(
                self.guarded(self.control(output_socket, validate_alive))
            )
        )

    async def next(self):
        item = await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
