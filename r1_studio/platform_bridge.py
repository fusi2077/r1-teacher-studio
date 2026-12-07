"""教学平台教室真机授权桥接（单向轮询，真机不进公网）。

教师电脑启动时传入 --platform-url 与 --platform-token（或设置环境变量
EDU_PLATFORM_URL / EDU_CLASSROOM_TOKEN），后台线程每 1.5 秒向教学平台
/skillpack/api/classroom/bridge/poll 发起单向 HTTPS POST：
  - 上报本机在线状态、急停序号与可选局域网学生遥控入口（classroom.py）；
  - 收到 estopTriggered 时立即调用 session.estop()；
  - 收到教师已批准的 nextJob（r1_skillpack / r1_python）后调用 session.run_skill（支持 trigger
    与摄像头实时 if 条件）或 session.run_python 执行，完成后回报结果。
"""

from __future__ import annotations

import json
import threading
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

from r1_studio.classroom import lan_addresses
from r1_studio.motion_library import MotionError, import_motion


class PlatformClassroomBridge:
    def __init__(
        self,
        session: Any,
        *,
        platform_url: str,
        token: str,
        poll_interval: float = 1.5,
        timeout: float = 8.0,
    ) -> None:
        self.session = session
        self.platform_url = platform_url.rstrip("/")
        self.token = token.strip()
        self.poll_interval = max(0.2, float(poll_interval))
        self.timeout = float(timeout)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._busy = False
        self._current_job_id: str | None = None
        self._last_estop_seq = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="r1-platform-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urlrequest.Request(
            f"{self.platform_url}{path}",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Classroom-Token": self.token,
            },
        )
        with urlrequest.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _lan_info(self) -> tuple[str | None, str | None]:
        gate = getattr(self.session, "classroom", None)
        if gate is None or not getattr(gate, "open", False):
            return None, None
        pin = str(getattr(gate, "pin", "") or "").strip() or None
        port = getattr(gate, "port", 8766)
        for row in lan_addresses():
            ip = str(row.get("ip") or "")
            if ip and not ip.startswith("192.168.123."):
                return f"http://{ip}:{port}", pin
        return None, pin

    def poll_once(self) -> dict[str, Any] | None:
        with self._lock:
            busy = self._busy
            job_id = self._current_job_id
            last_estop = self._last_estop_seq
        lan_url, lan_pin = self._lan_info()
        mode = str(getattr(self.session, "mode", "idle") or "idle")
        body: dict[str, Any] = {
            "connected": True,
            "busy": busy,
            "robotState": f"mode={mode}" + (" (hardware)" if getattr(self.session, "hardware", False) else " (simulate)"),
            "currentJobId": job_id,
            "lastEstopSeq": last_estop,
            "clientVersion": "r1-teacher-studio/test-2026-12",
        }
        if lan_url:
            body["lanUrl"] = lan_url
        if lan_pin:
            body["lanPin"] = lan_pin

        resp = self._post_json("/skillpack/api/classroom/bridge/poll", body)
        session_info = resp.get("session") or {}
        estop_seq = int(session_info.get("estopSeq") or 0)
        if resp.get("estopTriggered"):
            with self._lock:
                self._last_estop_seq = max(self._last_estop_seq, estop_seq)
            self.session.estop()
            return resp
        with self._lock:
            self._last_estop_seq = max(self._last_estop_seq, estop_seq)

        next_job = resp.get("nextJob")
        if isinstance(next_job, dict) and next_job.get("id"):
            self._execute_job(next_job)
        return resp

    def _merge_custom_motions(self, raw_motions: Any) -> None:
        if not isinstance(raw_motions, dict) or not raw_motions:
            return
        for motion_id, payload in raw_motions.items():
            if not isinstance(payload, dict):
                continue
            group = import_motion(payload)
            if motion_id:
                group["id"] = str(motion_id)
            self.session.save_motion_group(group)

    def _execute_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["id"])
        job_kind = str(job.get("jobKind") or "")
        payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}

        with self._lock:
            self._busy = True
            self._current_job_id = job_id

        status = "succeeded"
        message = "R1 执行完成"
        detail: dict[str, Any] = {"jobKind": job_kind}
        try:
            if job_kind == "r1_skillpack":
                self._merge_custom_motions(payload.get("customMotions"))
                steps = payload.get("steps") or []
                trigger = payload.get("trigger") if isinstance(payload.get("trigger"), dict) else None
                res = self.session.run_skill(steps, trigger=trigger)
                if not res.get("ok"):
                    status = "failed"
                    message = str(res.get("error") or getattr(self.session, "last_error", "") or "技能执行失败")
                else:
                    message = str(res.get("reply") or f"R1 已执行技能「{job.get('title') or job_id}」")
                detail["stepCount"] = len(steps)
            elif job_kind == "r1_python":
                code = str(payload.get("code") or "")
                res = self.session.run_python(code)
                if res.get("error"):
                    status = "failed"
                    message = str(res.get("error"))
                else:
                    message = str(res.get("reply") or "R1 Python 指令执行完成")
            else:
                status = "failed"
                message = f"R1 教师台不支持任务类型：{job_kind}"
        except (MotionError, Exception) as exc:
            status = "failed"
            message = str(exc) or type(exc).__name__
        finally:
            with self._lock:
                self._busy = False
                self._current_job_id = None

        try:
            self._post_json(
                f"/skillpack/api/classroom/bridge/jobs/{job_id}/report",
                {"status": status, "resultMessage": message[:480], "resultDetail": detail},
            )
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except (urlerror.URLError, TimeoutError, ValueError, OSError):
                pass
            except Exception:
                pass
            self._stop.wait(self.poll_interval)
