"""realtime.py 의 판정 규칙만 떼어 내 시험한다.

realtime.py 는 불러오는 순간 카메라와 AI 모델을 여는 스크립트다. 카메라나 GPU 없이 규칙을 확인하려고
소스에서 설정값과 필요한 클래스·함수 정의만 골라 실행한다. 규칙 코드를 복사하지 않으므로
realtime.py 를 고치면 시험에도 바로 반영된다.
"""
import ast
import math
import queue
import threading
import time
import types
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "realtime.py"
WANTED = {"Track", "ViolationCooldownGuard", "match_face", "cosine_sim", "get_face_thr",
          "clamp_thr", "base_face_thr", "notify_main_server"}


@pytest.fixture
def rules():
    ns = {"np": np, "math": math, "time": time, "threading": threading, "queue": queue,
          "deque": deque, "Counter": Counter}
    for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in WANTED:
            pass
        elif isinstance(node, ast.Assign) and all(
                isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
            try:
                ast.literal_eval(node.value)
            except ValueError:
                continue
        else:
            continue
        exec(compile(ast.Module([node], []), str(SOURCE), "exec"), ns)
    ns.update(DEBUG_POSE=False, DEBUG_MATCH=False, _notify_last_sent={},
              _notify_lock=threading.Lock(), _notify_queue=queue.Queue())
    return types.SimpleNamespace(ns=ns, **{n: ns[n] for n in WANTED})
