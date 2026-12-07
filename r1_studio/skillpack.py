"""技能包与具身 Python 指令。动作 id 与平台技能封装一致。

真机只执行已经在走跑白名单里的动作，以及动作库里的上肢关键帧。
坐下、蹲下不发给 R1。if 条件平台自己也不在仿真里求值，真机运行会拒绝带 if 的流程。
导出使用 eduplatform-skillpack/v4，包内布局与在线平台一致：skill.json 自带 package，另有 SKILL.md、WORKFLOW.md 和 references。文件名是技能 id，标题可以重复。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import secrets
import zipfile
from typing import Mapping

from r1_agent.catalog import Action, Catalog
from r1_studio.motion_library import ANGLE_CONVENTION, MotionError, export_motion, import_motion

SKILLPACK_SCHEMA = "eduplatform-skillpack/v4"
ACCEPTED_SCHEMAS = {"eduplatform-skillpack/v3", SKILLPACK_SCHEMA}
MAX_STEPS = 40
MAX_NEST = 3
# 真机试发：前后 0.5 m/s，1 步 1 秒，2 步 1.5 秒，3 步 2 秒。
# 连续走时每多一步只加 0.5 秒；2 秒整段会走出四步多。左右移仍是每步 1 秒。
# 多步合成一条速度，中间不再 StopMove。
SAGITTAL_STEP_S = 1.0
SAGITTAL_EXTRA_STEP_S = 0.5
LATERAL_STEP_S = 1.0
# 走完再停一下，避免下一条转向把还没落地的前后速度盖掉。
WALK_TURN_GAP_S = 0.35
# 这几项运行时用摄像头判断，不看试跑拨杆。
LIVE_IF = {"camera_near", "camera_person", "camera_person_near"}

# 平台积木 id → 真机白名单。None 表示真机拒绝。
BUILTIN_ACTIONS: dict[str, str | None] = {
    "walk_forward": "move_forward_slow",
    "walk_back": "move_backward_slow",
    "side_left": "move_left_slow",
    "side_right": "move_right_slow",
    "turn_left": "turn_left",
    "turn_right": "turn_right",
    "stand": "ready_pose",
    "sit": None,
    "crouch": None,
    "toss": "cheer_both",
    "wave": "wave_right",
    "wave_left": "wave_left",
    "raise_hand": "raise_hand_right",
    "salute": "salute_right",
    "nod": "nod",
    "shake_head": "shake_head",
    "stretch": "stretch",
    "point_left": "point_left",
    "point_right": "point_right",
    "present_left": "present_left",
    "present_right": "present_right",
    "come_here": "come_here",
    "open_arms": "open_arms",
    "hands_forward": "hands_forward",
    "clap": "clap",
    "look_left": "look",
    "look_right": "look_right",
}

BUILTIN_LABELS = {
    "walk_forward": "前进",
    "walk_back": "后退",
    "turn_left": "左转",
    "turn_right": "右转",
    "stand": "站立",
    "sit": "坐下",
    "crouch": "蹲下",
    "toss": "抛手",
    "wave": "招手",
    "raise_hand": "举手",
    "salute": "抱拳",
    "nod": "点头",
    "shake_head": "摇头",
    "stretch": "伸懒腰",
    "side_left": "左移",
    "side_right": "右移",
    "wave_left": "左手招手",
    "point_left": "向左指",
    "point_right": "向右指",
    "present_left": "这边请（左）",
    "present_right": "这边请（右）",
    "come_here": "请过来",
    "open_arms": "张开双臂",
    "hands_forward": "双手向前",
    "clap": "鼓掌",
    "look_left": "向左看",
    "look_right": "向右看",
}

PYTHON_GUIDE = """# 和课程平台同一套教学指令。循环、变量由页面里的 Python 先展开成 robot 调用。
# robot.stand()
# robot.sit()              # 本机不执行坐下、蹲下，技能包里可以保留
# robot.move(vx=0.2, seconds=2)
# robot.turn(degrees=90)   # 正数左转，负数右转
# robot.wave(times=2)
# robot.raise_hand()
# robot.salute()
# robot.nod(times=2)
# robot.say("你好")        # 教师台多出来的：说话
# robot.wait(seconds=1)    # 教师台多出来的：等待
# robot.stop()
"""


class SkillError(ValueError):
    pass


def _count(steps: list) -> int:
    total = 0
    for step in steps:
        total += 1
        if step.get("kind") == "for":
            total += _count(step.get("children") or [])
        elif step.get("kind") == "if":
            total += _count(step.get("then") or []) + _count(step.get("else") or [])
    return total


def _unit(action_id: str, source: str) -> str:
    if source == "custom":
        return "次"
    if action_id in ("walk_forward", "walk_back", "side_left", "side_right"):
        return "步"
    if action_id in ("turn_left", "turn_right"):
        return "度"
    if action_id in ("stand", "sit", "crouch"):
        return "秒"
    return "次"


def _check_amount(action_id: str, source: str, amount: float) -> float:
    if source == "custom":
        if int(amount) != amount or not 1 <= int(amount) <= 5:
            raise SkillError("自己录的动作只能重复 1～5 次。")
        return float(int(amount))
    if action_id in ("walk_forward", "walk_back", "side_left", "side_right"):
        if int(amount) != amount or not 1 <= int(amount) <= 10:
            raise SkillError("前进和后退是 1～10 步。")
        return float(int(amount))
    if action_id in ("turn_left", "turn_right"):
        value = int(amount)
        if value != amount or value < 15 or value > 360 or value % 15:
            raise SkillError("转向是 15～360 度，每 15 度一档。")
        return float(value)
    if action_id in ("stand", "sit", "crouch"):
        if amount < 0.5 or amount > 10:
            raise SkillError("站立、坐下、蹲下的保持时间是 0.5～10 秒。")
        return float(amount)
    if int(amount) != amount or not 1 <= int(amount) <= 20:
        raise SkillError("这个动作的次数超出范围。")
    return float(int(amount))


def validate_workflow(steps: list, groups: Mapping[str, dict], *, depth: int = 0) -> None:
    if not isinstance(steps, list):
        raise SkillError("技能流程必须是数组。")
    if _count(steps) > MAX_STEPS:
        raise SkillError(f"积木最多 {MAX_STEPS} 块。")
    for step in steps:
        if not isinstance(step, dict):
            raise SkillError("积木格式不对。")
        kind = step.get("kind")
        if kind == "wait":
            seconds = float(step.get("seconds") or 0)
            if seconds < 0.1 or seconds > 10:
                raise SkillError("等待要在 0.1～10 秒之间。")
            continue
        if kind == "say":
            text = str(step.get("text") or "").strip()
            if not text or len(text) > 40:
                raise SkillError("说话要写 1～40 个字。")
            continue
        if kind == "for":
            if depth + 1 >= MAX_NEST:
                raise SkillError("循环最多嵌套 3 层。")
            times = step.get("times")
            if not isinstance(times, int) or not 2 <= times <= 10:
                raise SkillError("循环次数要在 2～10 之间。")
            validate_workflow(step.get("children") or [], groups, depth=depth + 1)
            continue
        if kind == "if":
            validate_workflow(step.get("then") or [], groups, depth=depth + 1)
            validate_workflow(step.get("else") or [], groups, depth=depth + 1)
            continue
        if kind != "action":
            raise SkillError(f"不支持的积木 {kind}")
        source = "custom" if step.get("source") == "custom" else "builtin"
        action_id = str(step.get("id") or "")
        if source == "builtin" and action_id not in BUILTIN_ACTIONS:
            raise SkillError(f"未知动作 {action_id}")
        if source == "custom" and action_id not in groups:
            raise SkillError(f"动作库里没有 {action_id}")
        _check_amount(action_id, source, float(step.get("amount") or 1))


def _walk_action(action_id: str, steps: int, catalog: Catalog) -> Action:
    mapped = BUILTIN_ACTIONS[action_id]
    atom = catalog.actions[mapped]
    args = atom.args or {}
    if action_id in ("side_left", "side_right"):
        duration = round(LATERAL_STEP_S * steps, 3)
    else:
        duration = round(SAGITTAL_STEP_S + SAGITTAL_EXTRA_STEP_S * (steps - 1), 3)
    return Action(
        name=mapped,
        title=f"{BUILTIN_LABELS[action_id]}{steps}步",
        kind="move",
        args={
            "vx": float(args.get("vx") or 0.0),
            "vy": float(args.get("vy") or 0.0),
            "omega": float(args.get("omega") or 0.0),
            "duration": duration,
        },
    )


def _separate_walk_and_turn(planned: list[dict]) -> list[dict]:
    separated: list[dict] = []
    for index, step in enumerate(planned):
        if step.get("kind") == "if":
            step = {
                **step,
                "then": _separate_walk_and_turn(step.get("then") or []),
                "else": _separate_walk_and_turn(step.get("else") or []),
            }
        separated.append(step)
        nxt = planned[index + 1] if index + 1 < len(planned) else None
        action = step.get("action") if step.get("kind") == "catalog" else None
        following = nxt.get("action") if nxt and nxt.get("kind") == "catalog" else None
        if getattr(action, "kind", "") == "move" and getattr(following, "kind", "") == "turn":
            separated.append({"kind": "wait", "seconds": WALK_TURN_GAP_S})
    return separated


def _turn_action(action_id: str, degrees: float) -> Action:
    sign = 1.0 if action_id == "turn_left" else -1.0
    duration = abs(degrees) * math.pi / 180.0
    title = f"{'向左转' if sign > 0 else '向右转'}{int(degrees)}度"
    return Action(
        name=action_id,
        title=title,
        kind="turn",
        args={"vx": 0.0, "vy": 0.0, "omega": sign, "duration": round(duration, 3)},
    )


def _hold_ready(seconds: float) -> list[dict]:
    return [{"kind": "wait", "seconds": seconds}]


def expand_workflow(steps: list, groups: Mapping[str, dict], catalog: Catalog) -> list[dict]:
    """展开成可执行步骤。距离类 if 留到运行时用摄像头判断，其余 if 走试跑拨杆。"""
    validate_workflow(steps, groups)
    planned: list[dict] = []

    def walk(items: list) -> None:
        for step in items:
            kind = step.get("kind")
            if kind == "if":
                cond = str(step.get("cond") or step.get("condition") or "")
                if cond in LIVE_IF:
                    planned.append(
                        {
                            "kind": "if",
                            "cond": cond,
                            "meters": float(step.get("meters") or (1.0 if cond == "camera_near" else 2.0)),
                            "then": _expand_branch(step.get("then") or [], groups, catalog),
                            "else": _expand_branch(step.get("else") or [], groups, catalog),
                        }
                    )
                    continue
                branch = step.get("simBranch") or step.get("sim_branch")
                if branch == "then":
                    walk(step.get("then") or [])
                elif branch == "else":
                    walk(step.get("else") or [])
                else:
                    raise SkillError("判断要先选定试跑走「成立」或「否则」。导出的技能包仍会保留两边。")
                continue
            if kind == "wait":
                planned.append({"kind": "wait", "seconds": float(step["seconds"])})
                continue
            if kind == "say":
                planned.append({"kind": "say", "text": str(step["text"]).strip()})
                continue
            if kind == "for":
                for _ in range(int(step["times"])):
                    walk(step.get("children") or [])
                continue
            source = "custom" if step.get("source") == "custom" else "builtin"
            action_id = str(step["id"])
            amount = _check_amount(action_id, source, float(step.get("amount") or 1))
            if source == "custom":
                frames = groups[action_id]["frames"]
                for _ in range(int(amount)):
                    planned.append({"kind": "arm", "name": groups[action_id]["name"], "frames": frames})
                continue
            mapped = BUILTIN_ACTIONS[action_id]
            if mapped is None:
                label = BUILTIN_LABELS[action_id]
                raise SkillError(f"真机不执行{label}。这个动作只留在仿真技能包里。")
            if action_id in ("turn_left", "turn_right"):
                planned.append({"kind": "catalog", "action": _turn_action(action_id, amount)})
                continue
            if action_id == "stand":
                planned.append({"kind": "catalog", "action": catalog.actions[mapped]})
                planned.extend(_hold_ready(amount))
                continue
            if action_id in ("walk_forward", "walk_back", "side_left", "side_right"):
                planned.append({"kind": "catalog", "action": _walk_action(action_id, int(amount), catalog)})
                continue
            atom = catalog.actions[mapped]
            repeats = int(amount) if _unit(action_id, "builtin") == "次" else 1
            for _ in range(repeats):
                planned.append({"kind": "catalog", "action": atom})

    walk(steps)
    return _separate_walk_and_turn(planned)


def _expand_branch(steps: list, groups: Mapping[str, dict], catalog: Catalog) -> list[dict]:
    return expand_workflow(steps, groups, catalog)


def new_pack_id() -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    left = "".join(secrets.choice(alphabet) for _ in range(8))
    right = "".join(secrets.choice(alphabet) for _ in range(4))
    return f"sp_{left}_{right}"


def _export_amount(value) -> int | float:
    number = float(value)
    if number.is_integer():
        return int(number)
    return number


def _export_steps(steps: list) -> list:
    exported = []
    for step in steps:
        kind = step.get("kind")
        if kind == "for":
            exported.append(
                {
                    "kind": "for",
                    "times": int(step.get("times") or 1),
                    "var": step.get("var") or "i",
                    "children": _export_steps(step.get("children") or []),
                }
            )
        elif kind == "if":
            item = {
                "kind": "if",
                "cond": str(step.get("cond") or ""),
                "cond_label": str(step.get("cond_label") or step.get("condLabel") or ""),
                "sim_branch": str(step.get("sim_branch") or step.get("simBranch") or "then"),
                "then": _export_steps(step.get("then") or []),
                "else": _export_steps(step.get("else") or []),
            }
            if step.get("meters") is not None:
                item["meters"] = float(step["meters"])
            exported.append(item)
        elif kind == "action":
            source = "custom" if step.get("source") == "custom" else "builtin"
            exported.append(
                {
                    "kind": "action",
                    "id": str(step.get("id") or ""),
                    "source": source,
                    "amount": _export_amount(step.get("amount") or 1),
                    "unit": _unit(str(step.get("id") or ""), source),
                }
            )
        elif kind == "say":
            exported.append({"kind": "say", "text": str(step.get("text") or "").strip()})
        elif kind == "wait":
            exported.append({"kind": "wait", "seconds": float(step.get("seconds") or 0)})
        else:
            exported.append(dict(step))
    return exported


def _editor_steps(steps: list, groups: Mapping[str, dict]) -> list:
    edited = []
    for step in _label_steps(steps, groups):
        kind = step.get("kind")
        if kind == "for":
            edited.append({**step, "children": _editor_steps(step.get("children") or [], groups)})
        elif kind == "if":
            edited.append(
                {
                    **step,
                    "condLabel": step.get("condLabel") or step.get("cond_label") or "",
                    "simBranch": step.get("simBranch") or step.get("sim_branch") or "then",
                    "then": _editor_steps(step.get("then") or [], groups),
                    "else": _editor_steps(step.get("else") or [], groups),
                }
            )
        else:
            edited.append(step)
    return edited


def _capability_row(action_id: str) -> dict:
    if action_id in ("walk_forward", "walk_back", "side_left", "side_right"):
        low, high, step = 1, 10, 1
    elif action_id in ("turn_left", "turn_right"):
        low, high, step = 15, 360, 15
    elif action_id in ("stand", "sit", "crouch"):
        low, high, step = 0.5, 10, 0.5
    elif action_id == "toss":
        low, high, step = 1, 3, 1
    elif action_id in ("nod", "shake_head", "wave"):
        low, high, step = 1, 5, 1
    elif action_id in ("stretch", "raise_hand", "salute"):
        low, high, step = 1, 1, 1
    else:
        low, high, step = 1, 20, 1
    row = {
        "id": action_id,
        "source": "builtin",
        "description": BUILTIN_LABELS.get(action_id, action_id),
        "min": low,
        "max": high,
        "step": step,
        "unit": _unit(action_id, "builtin"),
    }
    if action_id in ("nod", "shake_head"):
        row["presentation_only"] = True
        row["description"] = BUILTIN_LABELS[action_id] + "（仅仿真显示，不是真机颈部控制）"
    return row


def _sha256(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _workflow_lines(steps: list, indent: int = 0) -> list[str]:
    lines = []
    pad = "  " * indent
    for index, step in enumerate(steps, start=1):
        kind = step.get("kind")
        if kind == "if":
            lines.append(f"{pad}{index}. 判断：{step.get('cond_label') or step.get('cond') or '条件'}。")
            lines.append(f"{pad}  - 成立时：")
            then_lines = _workflow_lines(step.get("then") or [], indent + 2)
            lines.extend(then_lines or [f"{pad}    无动作，继续下一步。"])
            lines.append(f"{pad}  - 不成立时：")
            else_lines = _workflow_lines(step.get("else") or [], indent + 2)
            lines.extend(else_lines or [f"{pad}    无动作，继续下一步。"])
        elif kind == "for":
            lines.append(f"{pad}{index}. 循环 {step.get('times')} 次：")
            lines.extend(_workflow_lines(step.get("children") or [], indent + 1))
        elif kind == "action":
            lines.append(f"{pad}{index}. {BUILTIN_LABELS.get(step.get('id'), step.get('id'))}：{step.get('amount')} {step.get('unit')}。")
        elif kind == "say":
            lines.append(f"{pad}{index}. 说话：\"{step.get('text') or ''}\"。" )
        elif kind == "wait":
            lines.append(f"{pad}{index}. 等待 {step.get('seconds')} 秒。")
    return lines


def _estimate_seconds(steps: list) -> float:
    total = 0.0
    for step in steps:
        kind = step.get("kind")
        if kind == "wait":
            total += float(step.get("seconds") or 0)
        elif kind == "say":
            total += 1.5
        elif kind == "action":
            amount = float(step.get("amount") or 1)
            action_id = str(step.get("id") or "")
            if action_id in ("walk_forward", "walk_back"):
                total += SAGITTAL_STEP_S + SAGITTAL_EXTRA_STEP_S * max(0, amount - 1)
            elif action_id in ("turn_left", "turn_right"):
                total += amount * math.pi / 180.0
            else:
                total += max(1.0, amount) * 0.8
        elif kind == "for":
            total += int(step.get("times") or 1) * _estimate_seconds(step.get("children") or [])
        elif kind == "if":
            total += max(_estimate_seconds(step.get("then") or []), _estimate_seconds(step.get("else") or []))
    return round(total, 3)


def _stamp(steps: list) -> list:
    stamped = []
    for step in steps:
        kind = step.get("kind")
        if kind == "for":
            stamped.append({**step, "children": _stamp(step.get("children") or [])})
        elif kind == "if":
            stamped.append(
                {
                    **step,
                    "then": _stamp(step.get("then") or []),
                    "else": _stamp(step.get("else") or []),
                }
            )
        elif kind == "action":
            source = "custom" if step.get("source") == "custom" else "builtin"
            stamped.append({**step, "source": source, "unit": _unit(str(step.get("id")), source)})
        else:
            stamped.append(dict(step))
    return stamped


def _ids(steps: list, source: str) -> list[str]:
    found = []
    for step in steps:
        if step.get("kind") == "action" and (step.get("source") == "custom") == (source == "custom"):
            if step.get("source", "builtin") == source or (source == "builtin" and step.get("source") != "custom"):
                found.append(str(step["id"]))
        elif step.get("kind") == "for":
            found.extend(_ids(step.get("children") or [], source))
        elif step.get("kind") == "if":
            found.extend(_ids(step.get("then") or [], source))
            found.extend(_ids(step.get("else") or [], source))
    return found


def _py_call(step: Mapping) -> str:
    action_id = str(step["id"])
    amount = step.get("amount")
    if step.get("source") == "custom":
        return f'robot.play({json.dumps(action_id)}, times={int(amount)})'
    unit = _unit(action_id, "builtin")
    if unit == "步":
        return f"robot.{action_id}(steps={int(amount)})"
    if unit == "度":
        return f"robot.{action_id}(degrees={int(amount)})"
    if unit == "秒":
        return f"robot.{action_id}(hold={amount:g})"
    return f"robot.{action_id}(times={int(amount)})"


def _render_py(steps: list, indent: int = 1) -> list[str]:
    pad = "    " * indent
    lines = []
    for step in steps:
        if step.get("kind") == "wait":
            lines.append(f"{pad}robot.wait({float(step['seconds']):g})")
        elif step.get("kind") == "say":
            lines.append(f"{pad}robot.say({json.dumps(str(step.get('text') or ''), ensure_ascii=False)})")
        elif step.get("kind") == "for":
            var_name = str(step.get("var") or step.get("varName") or "i")
            lines.append(f"{pad}for {var_name} in range({int(step['times'])}):")
            nested = _render_py(step.get("children") or [], indent + 1)
            lines.extend(nested or [f"{pad}    pass"])
        elif step.get("kind") == "if":
            lines.append(f"{pad}if robot.{step.get('cond') or 'condition'}():")
            lines.extend(_render_py(step.get("then") or [], indent + 1) or [f"{pad}    pass"])
            lines.append(f"{pad}else:")
            lines.extend(_render_py(step.get("else") or [], indent + 1) or [f"{pad}    pass"])
        elif step.get("kind") == "action":
            lines.append(f"{pad}{_py_call(step)}")
    return lines


def _label_steps(steps: list, groups: Mapping[str, dict]) -> list:
    labeled = []
    for step in steps:
        kind = step.get("kind")
        if kind == "for":
            labeled.append({**step, "children": _label_steps(step.get("children") or [], groups)})
        elif kind == "if":
            labeled.append(
                {
                    **step,
                    "then": _label_steps(step.get("then") or [], groups),
                    "else": _label_steps(step.get("else") or [], groups),
                }
            )
        elif kind == "say":
            labeled.append({"kind": "say", "text": str(step.get("text") or "").strip()})
        elif kind == "action":
            source = "custom" if step.get("source") == "custom" else "builtin"
            action_id = str(step.get("id") or "")
            if source == "custom":
                label = str(groups.get(action_id, {}).get("name") or action_id)
            else:
                label = BUILTIN_LABELS.get(action_id, action_id)
            labeled.append({**step, "source": source, "unit": _unit(action_id, source), "label": label})
        else:
            labeled.append(dict(step))
    return labeled


def _skill_markdown(pack_id: str, title: str, description: str, seconds: float, custom_count: int) -> str:
    summary = description.strip() or "（无额外说明）"
    return (
        f"---\nname: \"{pack_id}\"\ndescription: \"{summary}\"\n---\n\n"
        f"# {title}\n\n{summary}\n\n"
        "## 技能概况\n"
        "- 机器人：宇树 R1 人形。\n"
        f"- 技能 ID：{pack_id}；流程格式：{SKILLPACK_SCHEMA}。\n"
        f"- 预计时长：{seconds} 秒；有触发、等待或分支时，实际时长可能不同。\n"
        f"- 随附录制动作：{custom_count} 份。\n\n"
        "## 包内文件\n"
        "| 文件 | 内容 | 谁来维护 |\n"
        "| --- | --- | --- |\n"
        "| SKILL.md | 技能入口、使用方法和文件导航 | 平台自动整理 |\n"
        "| WORKFLOW.md | 技能目标、条件、处理步骤与结束规则 | 学生编写 |\n"
        "| references/CAPABILITIES.md | 动作范围和参数解释 | 平台自动整理 |\n"
        "| references/RUNTIME.md | 本次流程、启动条件和执行端对接 | 平台自动整理 |\n"
        "| references/SAFETY.md | 摄像头许可、停止和真机安全边界 | 平台自动整理 |\n"
        "| skill.json | 已确认的积木流程、触发条件和包信息 | 平台导出 |\n\n"
        "## 如何使用\n"
        "先阅读学生编写的 [WORKFLOW.md](WORKFLOW.md)，再核对[动作与参数](references/CAPABILITIES.md)、"
        "[运行与对接](references/RUNTIME.md)和[安全说明](references/SAFETY.md)。"
        "网页按 skill.json 的 workflow 执行；Markdown 不作为代码运行，也不会自动改写积木。\n"
        "skill.json 的 package 包含机型、工具目录、资源清单与文档/动作校验信息。\n"
        "actions/ 仅在引用录制动作时出现。不包含模型、API Key 或真机驱动。\n"
    )


def _workflow_markdown(title: str, description: str, steps: list) -> str:
    body = "\n".join(_workflow_lines(steps)) or "（没有步骤）"
    goal = description.strip() or f"按积木执行「{title}」。"
    return f"## 任务目标\n{goal}\n\n## 执行流程\n{body}\n"


def _capabilities_markdown() -> str:
    rows = "\n".join(
        f"| {item['id']} | {item['description']} | {item['min']}–{item['max']} | {item['unit']} |"
        for item in (_capability_row(action_id) for action_id in BUILTIN_LABELS)
    )
    return (
        "# 动作与参数说明\n\n## 支持的动作\n"
        "| ID | 说明 | 范围 | 单位 |\n| --- | --- | --- | --- |\n"
        f"{rows}\n\n"
        "R1 点头、摇头均为显示层头部动画，身体保持当前姿态；原模型没有可动颈部关节，不能当作真机颈部控制指令。\n\n"
        "## 参数与交互说明\n"
        "- 前进、后退的数字表示步数；转向表示角度；站立、坐下、蹲下表示保持秒数；其余动作表示次数。\n"
        "- 等待积木按秒暂停；说话积木由电脑浏览器朗读，不代表真机已经发声。\n"
        "- 循环只重复其中的步骤；判断根据对应条件选择一条分支。摄像头条件必须在运行时实际识别。\n"
        "- 摄像头条件中的左手、右手指人的自身左右，不是镜像画面的左右。设备不可用或识别失败应报错停止，不能当作条件不成立。\n"
    )


def _runtime_markdown(steps: list, trigger: Mapping | None) -> str:
    if trigger and trigger.get("kind") == "voice":
        start = f"先等麦克风听到「{trigger.get('wake') or ''}」，再开始。"
    elif trigger and trigger.get("kind") == "vision":
        start = "先等摄像头看到目标，再开始。"
    else:
        start = "没有额外启动条件，学生点击试跑后开始。"
    body = "\n".join(_workflow_lines(steps)) or "（没有步骤）"
    return (
        "# 运行与对接说明\n\n"
        "## 本次启动条件\n"
        f"{start}\n\n"
        "## 本次积木流程\n"
        "以下为 skill.json 的易读快照，便于核对；学生原始说明仍完整保存在 WORKFLOW.md。\n"
        f"{body}\n\n"
        "完整动作列表和参数范围见 [CAPABILITIES.md](CAPABILITIES.md)，开始前阅读 [SAFETY.md](SAFETY.md)。\n\n"
        "## 执行端对接\n"
        "读取 skill.json 顶层的 schema_version、model、workflow 和可选 trigger；package 中保存工具目录、资源清单和校验信息。\n"
        "workflow 的 kind 分别为 action（动作）、wait（等待）、say（说话）、for（循环）和 if（判断）。"
        "执行器必须识别这些类型和嵌套步骤，遇到未知类型或缺少动作资源时停止并提示，不应静默跳过。\n"
        "action 的 source=builtin 表示平台内置动作，source=custom 表示读取 actions/<id>.json。先核对机型与 amount/unit，再交给对应执行器。\n"
        "校验时读取 package.checksums，按对应文件原始字节计算 SHA-256；该清单覆盖说明和录制动作，不包含 skill.json 自身，也不等于签名或真机授权。\n\n"
        "## 运行说明\n"
        "1. 阅读 SKILL.md 和 WORKFLOW.md，了解用途、条件与步骤。\n"
        "2. 加载 skill.json 的 workflow、trigger 和引用的 actions/*.json。\n"
        "3. 学生点击试跑后，按编排好的顺序执行；摄像头条件在对应步骤实测。\n"
        "Markdown 说明供人和 AI 理解技能，不直接执行其中的代码。\n"
    )


def _safety_markdown() -> str:
    return (
        "# 平台安全边界\n\n"
        "- 仅浏览器仿真，hardware_authorized 恒为 false。真机需硬件侧转换、验收和授权。\n"
        "- 不执行 Markdown 中的 Python、Shell、JavaScript、外链或任意文件操作。只能使用已注册工具及其合法参数。\n"
        "- 学生确认流程后点击试跑；摄像头和麦克风需获得许可，不能由说明文档绕过。\n"
        "- 执行已经校验的固定流程。用户停止、切页或摄像头判断出错时结束，不自动重试动作。\n"
        "- 仿真播放完成不等于现实任务已完成，不编造传感器反馈。\n"
        "- 包内不包含 API Key、环境配置、账号或模型文件。\n"
    )


def build_skill_zip(
    *,
    pack_id: str,
    title: str,
    description: str,
    workflow: list,
    groups: Mapping[str, dict],
    trigger: Mapping | None = None,
    instructions: str = "",
) -> bytes:
    validate_workflow(workflow, groups)
    if not str(pack_id).replace("_", "").isalnum():
        raise SkillError("技能包 id 只能含字母、数字和下划线。")
    exported = _export_steps(workflow)
    skill_title = title.strip() or "未命名技能"
    skill_description = description.strip() or instructions.strip()
    seconds = _estimate_seconds(exported)
    used = []
    for action_id in _ids(exported, "custom"):
        if action_id not in used:
            used.append(action_id)
    builtin = []
    for action_id in _ids(exported, "builtin"):
        if action_id not in builtin:
            builtin.append(action_id)
    documents = {
        "SKILL.md": _skill_markdown(pack_id, skill_title, skill_description, seconds, len(used)),
        "WORKFLOW.md": _workflow_markdown(skill_title, skill_description, exported),
        "references/CAPABILITIES.md": _capabilities_markdown(),
        "references/RUNTIME.md": _runtime_markdown(exported, trigger),
        "references/SAFETY.md": _safety_markdown(),
    }
    encoded = {name: text.encode("utf-8") for name, text in documents.items()}
    checksums = {name: _sha256(payload) for name, payload in encoded.items()}
    for action_id in used:
        name = f"actions/{action_id}.json"
        payload = (json.dumps(export_motion(groups[action_id]), ensure_ascii=False, indent=2) + "\n").encode()
        encoded[name] = payload
        checksums[name] = _sha256(payload)
    from datetime import datetime

    skill = {
        "schema_version": SKILLPACK_SCHEMA,
        "id": pack_id,
        "title": skill_title,
        "description": skill_description,
        "model": "r1",
        "workflow": exported,
        "estimated_duration_s": seconds,
        "package": {
            "schema": "eduplatform-skill-bundle/v1",
            "layout": "compact",
            "entrypoint": "SKILL.md",
            "student_document": "WORKFLOW.md",
            "reference_documents": [
                "references/CAPABILITIES.md",
                "references/RUNTIME.md",
                "references/SAFETY.md",
            ],
            "execution_mode": "workflow",
            "workflow_entrypoint": "skill.json",
            "model": "r1",
            "hardware_authorized": False,
            "intended_runtime": "simulation",
            "angle_convention": ANGLE_CONVENTION,
            "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "created_by": {"accountType": "user", "username": "r1-teacher-studio", "group": ""},
            "blocks_used": builtin,
            "custom_actions": used,
            "capabilities": {
                "protocol": "eduplatform-skill-tools/v1",
                "model": "r1",
                "simulation_only": True,
                "actions": [_capability_row(action_id) for action_id in BUILTIN_LABELS],
                "observations": [
                    "camera_person",
                    "camera_left_hand",
                    "camera_right_hand",
                    "camera_both_hands",
                    "camera_near",
                    "camera_person_near",
                ],
                "other_tools": [
                    {"kind": "wait", "min_seconds": 0, "exclusive_minimum": True, "max_seconds": 10},
                    {"kind": "say", "max_characters": 40},
                ],
            },
            "checksums": checksums,
            "requires": ["eduplatform browser simulation runtime"],
        },
    }
    if trigger:
        skill["trigger"] = dict(trigger)
    encoded["skill.json"] = (json.dumps(skill, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in encoded.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _checksum_matches(expected: str, payload: bytes) -> bool:
    text = str(expected).strip()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    return text == hashlib.sha256(payload).hexdigest()


def load_skill_zip(blob: bytes) -> dict:
    """读入 v3 或 v4 技能包。不向机器人发令。"""
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile as error:
        raise SkillError("这不是技能包 zip。") from error
    with archive:
        names = set(archive.namelist())
        if "skill.json" not in names:
            raise SkillError("技能包里没有 skill.json。")
        skill_bytes = archive.read("skill.json")
        try:
            skill = json.loads(skill_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SkillError("skill.json 无法读取。") from error
        schema = skill.get("schema_version")
        if schema not in ACCEPTED_SCHEMAS:
            raise SkillError(f"不认识的技能包格式：{schema}")
        package = skill.get("package") if isinstance(skill.get("package"), dict) else {}
        for name, digest in (package.get("checksums") or {}).items():
            if name not in names or not digest:
                continue
            if not _checksum_matches(str(digest), archive.read(name)):
                raise SkillError(f"{name} 校验和不符。")
        if "manifest.json" in names:
            try:
                manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise SkillError("manifest.json 无法读取。") from error
            digest = (manifest.get("checksums") or {}).get("skill.json")
            if digest and not _checksum_matches(str(digest), skill_bytes):
                raise SkillError("skill.json 校验和不符。")
            missing = manifest.get("custom_actions_missing") or []
            if missing:
                raise SkillError("技能包缺少自定义动作：" + "、".join(str(item) for item in missing))
        workflow = skill.get("workflow") or []
        if not isinstance(workflow, list):
            raise SkillError("技能流程必须是数组。")
        groups: dict[str, dict] = {}
        for name in sorted(names):
            if not (name.startswith("actions/") and name.endswith(".json")):
                continue
            try:
                payload = json.loads(archive.read(name).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise SkillError(f"{name} 无法读取。") from error
            try:
                group = import_motion(payload)
            except MotionError as error:
                raise SkillError(str(error)) from error
            groups[group["id"]] = group
        validate_workflow(workflow, groups)
    return {
        "schema_version": schema,
        "id": str(skill.get("id") or ""),
        "title": str(skill.get("title") or "").strip(),
        "description": str(skill.get("description") or "").strip(),
        "instructions": str(skill.get("instructions") or "").strip(),
        "workflow": _editor_steps(workflow, groups),
        "groups": list(groups.values()),
        "trigger": skill.get("trigger") if isinstance(skill.get("trigger"), dict) else None,
    }


def _numeric(args: str, key: str, default: float) -> float:
    for part in args.split(","):
        piece = part.strip()
        if not piece:
            continue
        if "=" in piece:
            name, value = piece.split("=", 1)
            if name.strip() != key:
                continue
            return float(value.strip())
        if key == "degrees":
            return float(piece)
    return default


def compile_python(source: str, catalog: Catalog) -> list[dict]:
    """把教学 Python 编成和技能运行相同的步骤。不调用学生录的动作组。"""
    planned: list[dict] = []
    for index, raw in enumerate(source.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not line.startswith("robot.") or "(" not in line or not line.endswith(")"):
            raise SkillError(f"第 {index} 行：只支持 robot 的教学控制指令。")
        call = line[len("robot.") :]
        name, args = call[:-1].split("(", 1)
        if name == "stop":
            planned.append({"kind": "catalog", "action": catalog.actions["stop_move"]})
            break
        if name == "say":
            text = args.strip().strip("\"'“”")
            if not text or len(text) > 40:
                raise SkillError(f"第 {index} 行：say 要写 1～40 个字。")
            planned.append({"kind": "say", "text": text})
            continue
        if name == "wait":
            seconds = _numeric(args, "seconds", 1.0)
            if seconds < 0.1 or seconds > 10:
                raise SkillError(f"第 {index} 行：wait 要在 0.1～10 秒之间。")
            planned.append({"kind": "wait", "seconds": seconds})
            continue
        if name == "sit":
            raise SkillError(f"第 {index} 行：真机不执行坐下。")
        if name == "move":
            vx = max(-0.5, min(0.5, _numeric(args, "vx", 0.0)))
            seconds = _numeric(args, "seconds", 1.0)
            vy = _numeric(args, "vy", 0.0)
            if abs(vy) > 1e-3:
                raise SkillError(f"第 {index} 行：真机教学指令不支持横移 vy。")
            if seconds <= 0 or seconds > 10:
                raise SkillError(f"第 {index} 行：seconds 需在 0 到 10 秒之间。")
            if abs(vx) > 1e-3:
                title = "缓慢向前移动" if vx > 0 else "缓慢向后移动"
                planned.append(
                    {
                        "kind": "catalog",
                        "action": Action(
                            name="move_python",
                            title=title,
                            kind="move",
                            args={"vx": vx, "vy": 0.0, "omega": 0.0, "duration": seconds},
                        ),
                    }
                )
            continue
        if name == "turn":
            degrees = _numeric(args, "degrees", 0.0)
            if not degrees:
                raise SkillError(f"第 {index} 行：turn 需要 degrees 参数。")
            action_id = "turn_left" if degrees > 0 else "turn_right"
            planned.append({"kind": "catalog", "action": _turn_action(action_id, abs(degrees))})
            continue
        mapping = {
            "stand": "ready_pose",
            "wave": "wave_right",
            "raise_hand": "raise_hand_right",
            "salute": "salute_right",
            "nod": "nod",
            "shake_head": "shake_head",
            "stretch": "stretch",
            "toss": "cheer_both",
            # 平台新增的迎宾、带路动作（与 BUILTIN_ACTIONS 对齐）
            "wave_left": "wave_left",
            "point_left": "point_left",
            "point_right": "point_right",
            "present_left": "present_left",
            "present_right": "present_right",
            "come_here": "come_here",
            "open_arms": "open_arms",
            "hands_forward": "hands_forward",
            "clap": "clap",
            "look_left": "look",
            "look_right": "look_right",
            "side_left": "move_left_slow",
            "side_right": "move_right_slow",
        }
        if name not in mapping:
            raise SkillError(f"第 {index} 行：只支持 robot 的教学控制指令。")
        times = 1
        if name in ("wave", "nod", "wave_left", "come_here", "clap"):
            times = int(round(_numeric(args, "times", 1)))
            times = max(1, min(5, times))
        atom = catalog.actions[mapping[name]]
        for _ in range(times):
            planned.append({"kind": "catalog", "action": atom})
    if not planned:
        raise SkillError("没有可执行指令。")
    return planned


def groups_by_id(groups: list[dict]) -> dict[str, dict]:
    return {group["id"]: group for group in groups}


def ensure_motion(group: Mapping) -> dict:
    try:
        return export_motion(group)
    except MotionError as error:
        raise SkillError(str(error)) from error
