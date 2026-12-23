"""시험 준비: 시험용 DB에 테이블을 만들고 main.py 앱을 띄운다.

시험은 테이블을 비우고 다시 채우므로 이름이 `_test`로 끝나는 DB에서만 실행된다.
영상 분석(Register.py, realtime.py)은 GPU와 카메라가 필요해 여기서는 다루지 않는다.
"""
import os
import re
import sys
import types
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pymysql
import pytest

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("TEST_DATABASE_URL", "")
TABLES = ["users", "attendance", "raw_logs", "violations",
          "safety_zones", "construction_zone_details"]


def _connect():
    u = urlsplit(URL)
    return pymysql.connect(
        host=u.hostname, port=u.port or 3306, user=unquote(u.username or ""),
        password=unquote(u.password or ""), database=u.path.lstrip("/"),
        charset="utf8mb4", autocommit=True, cursorclass=pymysql.cursors.DictCursor,
    )


@pytest.fixture(scope="session")
def conn():
    if not URL:
        pytest.exit("TEST_DATABASE_URL 이 필요합니다. docs/10_테스트_명세서.md 를 참고하세요.", 2)
    if not urlsplit(URL).path.endswith("_test"):
        pytest.exit("시험용 DB 이름은 _test 로 끝나야 합니다. (운영 DB 보호)", 2)
    c = _connect()
    with c.cursor() as cur:
        for t in TABLES:
            cur.execute(f"DROP TABLE IF EXISTS {t}")
        sql = re.sub(r"--.*", "", (ROOT / "schema.sql").read_text(encoding="utf-8"))
        for stmt in filter(str.strip, sql.split(";")):
            cur.execute(stmt)
    yield c
    c.close()


@pytest.fixture(scope="session")
def main(conn):
    os.environ["DATABASE_URL"] = URL
    os.environ["OPENWEATHER_API_KEY"] = ""
    os.environ["KAKAO_MAP_KEY"] = "test-key"
    os.environ["SESSION_SECRET_KEY"] = "test-secret"
    sys.modules["Register"] = types.SimpleNamespace(MAX_FACES=30)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import main as module
    return module


@pytest.fixture(scope="session")
def _app(main):
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def client(_app, main, conn):
    """시험마다 DB와 서버 메모리 상태를 비운다."""
    with conn.cursor() as cur:
        for t in TABLES:
            cur.execute(f"DELETE FROM {t}")
    main._cached_zones = []
    for state in (main._user_zone_states, main._user_heart_rates,
                  main._user_hr_last_logged, main._pending_helmet_alerts,
                  main._user_env, main._unknown_violation_ids):
        state.clear()
    _app.cookies.clear()
    return _app


@pytest.fixture
def db(conn):
    def run(sql, *args):
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()
    return run
