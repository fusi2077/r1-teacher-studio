from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from r1_agent.catalog import load_catalog
from r1_agent.executor import SimulatedBackend
from r1_studio.camera import FrameSource
from r1_studio.platform_bridge import PlatformClassroomBridge
from r1_studio.session import StudioSession
from r1_studio.skillpack import compile_python


def _start_mock_platform(queue: list[dict], estop_state: dict):
    reports: list[dict] = []
    polls: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            assert self.headers.get("X-Classroom-Token") == "tok_test_r1_1234567890"
            if self.path == "/skillpack/api/classroom/bridge/poll":
                polls.append(body)
                last_seq = int(body.get("lastEstopSeq") or 0)
                cur_seq = int(estop_state["seq"])
                triggered = cur_seq > last_seq
                next_job = None if (triggered or body.get("busy") or not queue) else queue.pop(0)
                resp = {
                    "success": True,
                    "session": {"id": "1", "estopSeq": cur_seq, "robotType": "r1", "status": "open"},
                    "estopTriggered": triggered,
                    "nextJob": next_job,
                }
            elif self.path.startswith("/skillpack/api/classroom/bridge/jobs/") and self.path.endswith("/report"):
                reports.append({"path": self.path, "body": body})
                resp = {"success": True}
            else:
                self.send_response(404)
                self.end_headers()
                return
            blob = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", polls, reports


def test_compile_python_supports_all_new_platform_actions():
    catalog = load_catalog()
    planned = compile_python(
        "robot.wave_left(times=2)\nrobot.point_right()\nrobot.clap(times=2)\nrobot.look_left()\nrobot.side_left()",
        catalog,
    )
    assert [step["action"].name for step in planned] == [
        "wave_left",
        "wave_left",
        "point_right",
        "clap",
        "clap",
        "look",
        "move_left_slow",
    ]


def test_r1_bridge_runs_skill_with_live_if_and_handles_estop(tmp_path):
    queue = [
        {
            "id": "42",
            "jobKind": "r1_skillpack",
            "title": "开放日迎宾",
            "payload": {
                "steps": [
                    {"kind": "action", "id": "wave_left", "amount": 1, "source": "builtin"},
                    {
                        "kind": "if",
                        "cond": "camera_person_near",
                        "meters": 1.8,
                        "then": [{"kind": "action", "id": "point_right", "amount": 1, "source": "builtin"}],
                        "else": [{"kind": "action", "id": "nod", "amount": 1, "source": "builtin"}],
                    },
                ],
            },
        },
        {
            "id": "43",
            "jobKind": "r1_python",
            "title": "Python 鼓掌",
            "payload": {"code": "robot.clap(times=2)\nrobot.look_left()"},
        },
    ]
    estop_state = {"seq": 0}
    server, url, polls, reports = _start_mock_platform(queue, estop_state)
    try:
        session = StudioSession(
            backend=SimulatedBackend(),
            camera=FrameSource(None),
            hardware=False,
            groups_path=tmp_path / "custom_groups.json",
        )
        bridge = PlatformClassroomBridge(session, platform_url=url, token="tok_test_r1_1234567890")
        bridge.poll_once()
        bridge.poll_once()

        assert len(reports) == 2
        assert reports[0]["body"]["status"] == "succeeded"
        assert reports[1]["body"]["status"] == "succeeded"
        assert any("ARM wave_left" in ev for ev in session.backend.events)
        assert any("ARM clap" in ev for ev in session.backend.events)

        estop_state["seq"] = 1
        session.backend.events.clear()
        resp = bridge.poll_once()
        assert resp is not None and resp["estopTriggered"] is True
        assert any("STOP" in ev for ev in session.backend.events)
        assert len(polls) == 3
    finally:
        server.shutdown()
        server.server_close()
