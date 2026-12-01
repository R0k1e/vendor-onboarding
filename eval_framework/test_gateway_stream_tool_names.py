import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from eval_framework.backends.inference_gateway import _handler_class

@pytest.mark.parametrize("wire,name", [
    ("anthropic", "Bash"),
    ("anthropic", "mcp__gw__Bash"),
    ("anthropic", "mcp__external__Read"),
    ("openai-responses", "mcp__gw__Bash"),
])
def test_same_wire_relay_passes_tool_names_through_unchanged(wire, name):
    gateway = SimpleNamespace(config=SimpleNamespace(), log=Mock(), note_usage=Mock())
    handler = _handler_class(gateway)
    frame = {"type": "content_block_start", "index": 0, "content_block": {
        "type": "tool_use", "id": "toolu_test", "name": name, "input": {}}}
    delta = {"type": "content_block_delta", "index": 0, "delta": {
        "type": "input_json_delta", "partial_json": '{"command":"echo OK"}'}}
    lines = ["event: content_block_start", "data: " + json.dumps(frame), "",
             "data: " + json.dumps(delta), "", 'data: {"type":"message_stop"}', ""]
    output = []
    fake = SimpleNamespace(_begin_sse=Mock(), _trace=SimpleNamespace(observe=Mock(), outcome=None),
                           _client_write=output.append, _client_flush=Mock())
    handler._relay(fake, SimpleNamespace(iter_lines=lambda: iter(lines)), wire=wire,
                   request_id="test", cache_key="test")
    actual = [json.loads(x[5:]) for x in output if x.startswith("data:")]
    assert actual[0] == frame
    assert actual[1] == delta
    assert actual[2] == {"type": "message_stop"}
