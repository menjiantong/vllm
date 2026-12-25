# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise the actual ADD sender, in-process ZMQ receiver and vLLM request decoder."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import zmq

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType, core
from vllm.v1.engine import dsv41_output as checked
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


def req():
    return EngineCoreRequest(
        request_id="unique-request",
        prompt_token_ids=[9, 44, 129279] * 423,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=6144, temperature=1.0, seed=821),
        pooling_params=None,
        arrival_time=0.1,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        client_index=0,
        current_wave=3,
    )


def sent(r, kind=EngineCoreRequestType.ADD):
    calls = []

    async def send(message, engine):
        calls.append((message, engine))

    client = SimpleNamespace(
        encoder=MsgpackEncoder(), _send_input_message=send, core_engine=b"57"
    )
    asyncio.run(AsyncMPClient._send_input(client, kind, r))
    assert len(calls) == 1 and calls[0][1] == b"57"
    return calls[0][0]


def check(request):
    expected = req()
    assert request.request_id == expected.request_id
    assert request.prompt_token_ids == expected.prompt_token_ids
    assert (
        request.sampling_params.seed == 821
        and request.sampling_params.max_tokens == 6144
    )
    assert request.current_wave == 3 and request.mm_features is None


@pytest.mark.parametrize("damage", [(), (0,), (1,), (2,), (0, 1), (0, 1, 2)])
def test_add_real_socket(monkeypatch, tmp_path, damage):
    monkeypatch.setenv("DSV41_CHECKED_ADD", "1")
    monkeypatch.setenv("VERL_DSV41_TP1_AUDIT_DIR", str(tmp_path))
    monkeypatch.setattr(checked, "_record_counts", {})
    kind, frame = sent(req())
    assert len(frame) >= 24576 and len(frame) % 3 == 0
    data = bytearray(frame)
    for i in damage:
        data[i * len(frame) // 3 + 23] ^= 1

    class Done(Exception):
        pass

    calls = []

    def record(msg):
        calls.append(msg)
        raise Done

    class Start:
        def set(self):
            assert router.poll(5000, zmq.POLLIN)
            identity, _ = router.recv_multipart()
            router.send_multipart([identity, kind, data])

    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as router:
        router.setsockopt(zmq.LINGER, 0)
        port = router.bind_to_random_port("tcp://127.0.0.1")
        proc = SimpleNamespace(
            tensor_ipc_receiver=None,
            engine_index=57,
            _make_ready_response=lambda: {"test": True},
            preprocess_add_request=lambda r: r,
            input_queue=SimpleNamespace(put_nowait=record),
        )
        exception = (
            pytest.raises(ValueError, match="DSV41_ADD_INTEGRITY_FAILURE")
            if len(damage) == 3
            else pytest.raises(Done)
        )
        with exception:
            core.EngineCoreProc.process_input_sockets(
                proc, [f"tcp://127.0.0.1:{port}"], None, b"57", Start()
            )
    if len(damage) == 3:
        assert not calls and not list(tmp_path.iterdir())
        return
    assert len(calls) == 1 and calls[0][0] == EngineCoreRequestType.ADD
    check(calls[0][1])
    (rec,) = tmp_path.glob("transport-add-first-*.json")
    assert json.loads(rec.read_text())["copies"] == 3 - len(damage)
    assert bool(list(tmp_path.glob("transport-add-repaired-*.json"))) == bool(damage)


def test_control_unmodified(monkeypatch):
    monkeypatch.setenv("DSV41_CHECKED_ADD", "1")
    ty, *frames = sent(["r"], EngineCoreRequestType.ABORT)
    assert ty == EngineCoreRequestType.ABORT.value
    assert MsgpackDecoder().decode(frames) == ["r"]


def test_feature_off(monkeypatch):
    monkeypatch.delenv("DSV41_CHECKED_ADD", raising=False)
    ty, *frames = sent(req())
    assert ty == EngineCoreRequestType.ADD.value
    check(MsgpackDecoder(EngineCoreRequest).decode(frames))


def test_multiframe_and_disagreement(monkeypatch):
    monkeypatch.delenv("VERL_DSV41_TP1_AUDIT_DIR", raising=False)
    frames = [b"a", b"x" * 33333, b"end"]
    buf = checked.protect_utility(frames)
    assert checked.recover_add([buf], 57) == frames
    other = checked.protect_utility([b"b", *frames[1:]])
    with pytest.raises(ValueError, match="DSV41_ADD_INTEGRITY_FAILURE"):
        checked.recover_add([buf[: len(buf) // 3] + other[len(buf) // 3 :]], 57)
    with pytest.raises(ValueError, match="DSV41_ADD_INTEGRITY_FAILURE"):
        checked.recover_add([buf[:-1]], 57)


def test_output_replay_and_acknowledgement(monkeypatch, tmp_path):
    from vllm.v1.engine import EngineCoreOutputs

    monkeypatch.setenv(
        "DSV41_OUTPUT_HOSTS", " ".join(f"192.0.2.{i}" for i in range(1, 9))
    )
    monkeypatch.setenv("DSV41_OUTPUT_DP", "128")
    monkeypatch.setenv("TP1_ATTEMPT", str(tmp_path))
    monkeypatch.delenv("VERL_DSV41_TP1_AUDIT_DIR", raising=False)
    assert checked.location(17)[:2] == ("192.0.2.2", "192.0.2.1")
    with pytest.raises(ValueError):
        checked.location(128)
    monkeypatch.setenv("DSV41_OUTPUT_DP", "127")
    with pytest.raises(ValueError):
        checked.location(17)

    # Keep the actual encoder and replay queue. Skip only the listener thread.
    monkeypatch.setattr(checked.threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(
        checked,
        "location",
        lambda engine: ("127.0.0.1", "127.0.0.1", tmp_path / "test.json"),
    )
    producer = checked.Producer(17)
    decoder = MsgpackDecoder(EngineCoreOutputs)

    async def receive(packet, sequence):
        reader = asyncio.StreamReader()
        reader.feed_data(packet)
        reader.feed_eof()
        return await checked.receive_record(reader, 17, sequence)

    try:
        for i in range(2):
            outputs = EngineCoreOutputs(engine_index=17, wave_complete=i)
            producer.publish(MsgpackEncoder(), decoder, outputs, i)
        first = producer.reply(0)
        assert producer.reply(0) == first
        broken = bytearray(first)
        broken[-1] ^= 1
        with pytest.raises(ValueError, match="digest"):
            asyncio.run(receive(broken, 0))
        with pytest.raises(ValueError, match="sequence"):
            asyncio.run(receive(first, 1))
        frames, _ = asyncio.run(receive(producer.reply(0), 0))
        assert decoder.decode(frames).wave_complete == 0
        second = producer.reply(1)
        assert list(producer.pending) == [1]
        with pytest.raises(ValueError, match="unavailable"):
            producer.reply(0)
        frames, _ = asyncio.run(receive(second, 1))
        assert decoder.decode(frames).wave_complete == 1
    finally:
        producer.sock.close()
