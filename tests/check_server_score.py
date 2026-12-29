"""Exercise the server's model-free score routes over HTTP."""
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
root = f"http://127.0.0.1:{port}"


def call(route, body=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(root + route, data), timeout=10) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


server = subprocess.Popen([sys.argv[1], "--port", str(port)])
try:
    for _ in range(100):
        try:
            status, health = call("/health")
            break
        except OSError:
            time.sleep(.1)
    else:
        raise SystemExit("server did not start")
    ops = ["half_time", "double_time", "transpose", "melody_to_instrument", "swap_lanes", "drop_chords", "rephrase_6_8",
           "rephrase_4_4", "rephrase_7_8", "backing_6_8"]
    assert status == 200 and health["status"] == "ok" and health["score_transforms"] == ops
    props = call("/props")[1]
    assert props["score_transforms"] == ops and "/score/transform" in props["routes"]

    score = ('X:1\nM:4/4\nL:1/32\nQ:1/4=120.5\nK:Am\n% verse\n'
             'V: Vocal\n"Am"e32|\nV: Ins\nA,32|\n')
    for op in ops:
        if op in ("rephrase_4_4", "backing_6_8"):
            continue  # they take 6/8, below
        status, reply = call("/score/transform", {"abc": score, "op": op, "semitones": 2})
        assert status == 200 and reply["success"] and reply["changed"] and reply["bars"] == (2 if op == "rephrase_7_8" else 1), (op, reply)
        assert reply["bpm"] == {"half_time": 60.25, "double_time": 241, "rephrase_6_8": 90.375, "rephrase_7_8": 241}.get(op, 120.5), (op, reply)
        if op == "rephrase_6_8":
            assert "M:6/8\n" in reply["abc"]
            status, unchanged = call("/score/transform", {"abc": reply["abc"], "op": op})
            assert status == 200 and not unchanged["changed"] and unchanged["abc"] == reply["abc"]
            status, back = call("/score/transform", {"abc": reply["abc"], "op": "rephrase_4_4"})
            assert status == 200 and back["changed"] and back["bpm"] == 120.5 and "M:4/4\n" in back["abc"], back
            status, backed = call("/score/transform", {"abc": reply["abc"], "op": "backing_6_8"})
            assert status == 200 and backed["changed"] and backed["bpm"] == 90.375 and "M:6/8\n" in backed["abc"], backed
    for body in ({"op": "transpose"}, {"abc": score, "op": "reverse"}, {"abc": score, "op": "transpose"},
                 {"abc": score, "op": "transpose", "semitones": 1.5}, {"abc": "X:1\n", "op": "drop_chords"}):
        status, reply = call("/score/transform", body)
        assert status == 400 and reply["success"] is False and reply["error"], (body, reply)
finally:
    server.kill()
    server.wait()
