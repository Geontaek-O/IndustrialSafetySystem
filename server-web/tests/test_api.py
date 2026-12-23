"""웹·API 서버 기능 시험. 번호는 docs/10_테스트_명세서.md 의 시험 번호와 같다."""
import io
import time

import pytest

WORKER = "worker1@test.com"
ADMIN = "admin@test.com"
INSIDE, OUTSIDE = (37.2125, 126.9525), (37.2200, 126.9600)
SQUARE = [{"lat": 37.212, "lng": 126.952}, {"lat": 37.213, "lng": 126.952},
          {"lat": 37.213, "lng": 126.953}, {"lat": 37.212, "lng": 126.953}]


def join(client, email=WORKER, name="홍길동", password="pw-1234"):
    return client.post("/register", headers={"Accept": "application/json"},
                       data={"name": name, "email": email, "password": password})


def app_login(client, email=WORKER, password="pw-1234"):
    return client.post("/api/login", json={"email": email, "password": password})


def as_admin(client, db):
    join(client, ADMIN, "관리자")
    db("UPDATE users SET isAdmin = 1 WHERE email = %s", ADMIN)
    client.post("/login", data={"email": ADMIN, "password": "pw-1234"})


def save_zones(client, *zones):
    return client.post("/api/zones", json={"zones": [
        {"type": t, "label": n, "color": "#f00", "path": p} for t, n, p in zones]})


def move(client, pos, email=WORKER):
    r = client.post("/api/send_location", json={"email": email, "lat": pos[0], "lon": pos[1]})
    assert r.status_code == 200
    return r.json()


def heart(client, bpm, status):
    return client.post("/api/send_heart_rate",
                       json={"email": WORKER, "bpm": bpm, "avg_bpm": bpm, "status": status})


def violation(client, name="홍길동", vtype="안전모 미착용", track_id=None):
    return client.post("/api/violation", json={
        "name": name, "type": vtype, "image_url": "/evidence/x.jpg", "track_id": track_id})


def status_of(db):
    return db("SELECT status FROM users WHERE email = %s", WORKER)[0]["status"]


# ── 계정 (FR-1) ─────────────────────────────────────────────
def test_tc01_register(client, db):
    assert join(client).json()["success"] is True
    assert list(db("SELECT name, status FROM users")) == [{"name": "홍길동", "status": "미출근"}]


def test_tc02_register_requires_fields(client, db):
    r = client.post("/register", headers={"Accept": "application/json"}, data={"name": "홍길동"})
    assert r.status_code == 400
    assert not db("SELECT id FROM users")


def test_tc03_duplicate_email_rejected(client, db):
    join(client)
    assert join(client, name="다른사람").json()["success"] is False
    assert len(db("SELECT id FROM users")) == 1


def test_tc04_login_records_attendance_once(client, db):
    join(client)
    assert app_login(client).json()["success"] is True
    app_login(client)
    assert len(db("SELECT id FROM attendance")) == 1
    assert status_of(db) == "출근 중"


def test_tc05_login_wrong_password(client, db):
    join(client)
    assert app_login(client, password="wrong").status_code == 401
    assert not db("SELECT id FROM attendance")


# ── 위험구역 (FR-3) ─────────────────────────────────────────
def test_tc06_zone_save_permission(client, db):
    zone = ("DANGER", "위험구역 #1", SQUARE)
    assert save_zones(client, zone).status_code == 401
    client.get("/guest_login")
    assert save_zones(client, zone).status_code == 403
    client.cookies.clear()
    as_admin(client, db)
    assert save_zones(client, zone).status_code == 200
    assert save_zones(client, ("OTHER", "x", SQUARE)).status_code == 400
    assert len(db("SELECT id FROM safety_zones")) == 1


def test_tc07_zone_alert_only_on_change(client, db):
    join(client)
    as_admin(client, db)
    save_zones(client, ("DANGER", "위험구역 #1", SQUARE))
    path = [OUTSIDE] * 5 + [INSIDE] * 30 + [OUTSIDE] * 5
    alerts = [(i, a["action"]) for i, p in enumerate(path) if (a := move(client, p)["zone_alert"])]
    assert alerts == [(5, "enter"), (35, "exit")]
    assert len(db("SELECT id FROM raw_logs")) == 40


def test_tc08_overlapping_zones_pick_danger(client, db):
    join(client)
    as_admin(client, db)
    save_zones(client, ("SAFE", "안전구역", SQUARE), ("DANGER", "위험구역 #1", SQUARE))
    assert move(client, INSIDE)["zone_alert"]["zone_name"] == "위험구역 #1"
    assert status_of(db) == "위험구역"


def test_tc09_safe_zone_has_no_alert(client, db):
    join(client)
    as_admin(client, db)
    save_zones(client, ("SAFE", "안전구역", SQUARE))
    assert move(client, INSIDE)["zone_alert"] is None


@pytest.mark.parametrize("pos,path,expected", [
    (INSIDE, SQUARE, True), (OUTSIDE, SQUARE, False), (INSIDE, SQUARE[:2], False)])
def test_tc10_point_in_polygon(main, pos, path, expected):
    assert main.point_in_polygon(*pos, path) is expected


# ── 심박 (FR-2) ─────────────────────────────────────────────
def test_tc11_heart_rate_logged_on_change_only(client, db):
    join(client)
    for bpm, s in [(75, "NORMAL"), (130, "TOO_HIGH"), (132, "TOO_HIGH"), (80, "NORMAL"), (78, "NORMAL")]:
        assert heart(client, bpm, s).status_code == 200
    rows = [r["violation_type"] for r in db("SELECT violation_type FROM violations ORDER BY id")]
    assert rows == ["심박 위험·빈맥 (130 bpm)", "심박 정상 회복 (80 bpm)"]


# ── 긴급 요청 (FR-4) ────────────────────────────────────────
def impact(client):
    return client.post("/api/emergency_sos", json={"email": WORKER, "emergency_type": "IMPACT", "message": ""})


def test_tc12_impact_sets_emergency(client, db):
    join(client)
    impact(client)
    assert status_of(db) == "긴급"
    assert db("SELECT image_url FROM violations")[0]["image_url"] == "emergency_impact"


def test_tc13_impact_ignored_when_helmet_off(client, db):
    join(client)
    violation(client)
    impact(client)
    assert status_of(db) != "긴급"
    assert not db("SELECT id FROM violations WHERE image_url = 'emergency_impact'")


@pytest.mark.parametrize("text,is_sos", [("살려주세요", True), ("점심 먹으러 가자", False), ("", False)])
def test_tc14_voice_sos_keyword(client, db, main, monkeypatch, text, is_sos):
    """음성 인식 결과를 고정하고 단어 판정과 기록만 확인한다."""
    monkeypatch.setattr(main, "_recognize_korean", lambda wav: text)
    join(client)
    r = client.post("/api/stt_alert", data={"email": WORKER, "lat": "37.2", "lon": "126.9"},
                    files={"audio": ("a.wav", io.BytesIO(b"RIFF"), "audio/wav")})
    assert r.json()["is_sos"] is is_sos
    assert len(db("SELECT id FROM violations")) == int(is_sos)


# ── 영상 사건과 알림 응답 (FR-4) ────────────────────────────
def test_tc15_violation_alert_delivered_once(client, db):
    join(client)
    violation(client)
    first, second = move(client, OUTSIDE), move(client, OUTSIDE)
    assert first["helmet_alert"]["type"] == "안전모 미착용"
    assert second["helmet_alert"] is None
    assert db("SELECT id FROM violations WHERE violation_type = '안전모 미착용'")


def test_tc16_unknown_person_recorded_without_alert(client, db):
    join(client)
    violation(client, name="unknown")
    assert db("SELECT name FROM violations")[0]["name"] == "미식별자"
    assert move(client, OUTSIDE)["helmet_alert"] is None


def test_tc17_expired_alert_not_delivered(client, db, main):
    join(client)
    violation(client)
    main._pending_helmet_alerts[WORKER][0]["ts"] -= main.HELMET_ALERT_TTL + 1
    assert move(client, OUTSIDE)["helmet_alert"] is None


def test_tc18_void_unknown_after_identified(client, db):
    """이름이 확정된 사람(추적 3번)의 미식별 기록만 지우고 다른 미식별자(4번)는 남긴다."""
    join(client)
    violation(client, name="unknown", track_id=3)
    violation(client, name="unknown", track_id=4)
    violation(client)
    r = client.post("/api/void_violation", json={"track_id": 3, "replaced_by": "홍길동"})
    assert r.json()["voided"] == 1
    assert len(db("SELECT id FROM violations WHERE name = '미식별자'")) == 1
    assert client.post("/api/void_violation", json={"track_id": 3}).json()["voided"] == 0


# ── 조회와 화면 (FR-5, NFR-3) ───────────────────────────────
def test_tc19_logout_hides_and_login_restores_marker(client, db):
    join(client)
    app_login(client)
    move(client, OUTSIDE)
    client.get("/guest_login")
    names = lambda: [r["name"] for r in client.get("/api/get_recent_logs").json()["logs"]]
    assert names() == ["홍길동"]
    client.post("/api/logout", json={"email": WORKER})
    assert names() == []
    app_login(client)
    assert names() == ["홍길동"]


def test_tc20_status_list_shows_heart_state(client, db):
    join(client)
    app_login(client)
    heart(client, 130, "TOO_HIGH")
    client.get("/guest_login")
    user = client.get("/api/worker_status_list").json()["users"][0]
    assert user["status"] == "출근중"
    assert user["hr_bpm"] == 130 and user["hr_level"] == "danger"


def test_tc21_violation_csv(client, db):
    join(client)
    as_admin(client, db)
    violation(client)
    r = client.get("/api/download_violations")
    assert r.status_code == 200
    assert "안전모 미착용" in r.content.decode("utf-8-sig")


@pytest.mark.parametrize("path", ["/index", "/map", "/tables", "/charts", "/daily_report", "/mypage"])
def test_tc22_pages_require_login_and_render(client, db, path):
    r = client.get(path, follow_redirects=False)
    assert r.status_code in (302, 303, 307) and "/login" in r.headers["location"]
    as_admin(client, db)
    assert client.get(path).status_code == 200


# ── 긴급 상태 유지 (FR-4.6) ─────────────────────────────────
def test_tc23_emergency_kept_until_admin_resolves(client, db):
    join(client)
    impact(client)
    move(client, OUTSIDE)
    app_login(client)
    client.post("/api/logout", json={"email": WORKER})
    assert status_of(db) == "긴급"
    resolve = lambda: client.post("/api/emergency/resolve", json={"email": WORKER}).status_code
    assert resolve() == 401
    client.get("/guest_login")
    assert resolve() == 403
    client.cookies.clear()
    as_admin(client, db)
    assert resolve() == 200
    assert status_of(db) == "출근 중"
    assert resolve() == 404


# ── 온습도 (FR-2.7) ─────────────────────────────────────────
def env(client, temp, humid, alert):
    return client.post("/api/send_iot_data", json={
        "email": WORKER, "temperature": temp, "humidity": humid, "heat_alert": alert})


def test_tc24_iot_data_saved_and_shown(client, db):
    join(client)
    app_login(client)
    for args in [(28.0, 50.0, False), (36.0, 70.0, True), (36.5, 71.0, True)]:
        assert env(client, *args).status_code == 200
    assert len(db("SELECT id FROM raw_logs WHERE sensor_type = 'TEMPERATURE'")) == 3
    assert [r["violation_type"] for r in db("SELECT violation_type FROM violations")] == ["열사병 위험 (36.0°C · 70%)"]
    client.get("/guest_login")
    user = client.get("/api/worker_status_list").json()["users"][0]
    assert (user["env_temp"], user["env_humid"], user["heat_alert"]) == (36.5, 71.0, True)


def test_tc25_iot_data_requires_values(client, db):
    join(client)
    assert client.post("/api/send_iot_data", json={"email": WORKER}).status_code == 400
    assert not db("SELECT id FROM raw_logs")


# ── 앱의 구역 해석 (FR-3.5) ─────────────────────────────────
def test_tc26_response_tells_current_danger_zone(client, db):
    """알림은 바뀔 때만 오지만, 머무는 동안에도 어느 위험구역인지 알 수 있어야 한다."""
    join(client)
    as_admin(client, db)
    save_zones(client, ("DANGER", "위험구역 #1", SQUARE))
    replies = [move(client, p) for p in (OUTSIDE, INSIDE, INSIDE, OUTSIDE)]
    assert [r["danger_zone"] for r in replies] == [None, "위험구역 #1", "위험구역 #1", None]


# ── 비밀번호와 조회 권한 ────────────────────────────────────
def test_tc27_password_stored_as_hash(client, db):
    join(client)
    join(client, "worker2@test.com", "김철수")
    a, b = [r["password"] for r in db("SELECT password FROM users")]
    assert a.startswith("pbkdf2_sha256$") and "pw-1234" not in a
    assert a != b   # 같은 비밀번호라도 솔트가 달라 값이 다르다


def test_tc28_plain_password_upgraded_on_login(client, db):
    join(client)
    db("UPDATE users SET password = 'old-plain' WHERE email = %s", WORKER)
    assert app_login(client, password="wrong").status_code == 401
    assert app_login(client, password="old-plain").status_code == 200
    assert db("SELECT password FROM users")[0]["password"].startswith("pbkdf2_sha256$")
    assert app_login(client, password="old-plain").status_code == 200


def test_tc29_only_admin_resets_password(client, db):
    join(client)
    reset = lambda: client.post("/api/admin/reset_password", json={"email": WORKER})
    assert reset().status_code == 401
    client.get("/guest_login")
    assert reset().status_code == 403
    client.cookies.clear()
    as_admin(client, db)
    temporary = reset().json()["temporary_password"]
    assert app_login(client).status_code == 401
    assert app_login(client, password=temporary).status_code == 200


@pytest.mark.parametrize("path", [
    "worker_status_list", "get_recent_logs", "get_violations", "emergency_events",
    "email_name_map", f"worker_logs/{WORKER}", f"worker_detail/{WORKER}"])
def test_tc30_personal_data_requires_session(client, path):
    assert client.get(f"/api/{path}").status_code == 401
    client.get("/guest_login")
    assert client.get(f"/api/{path}").status_code == 200


def test_tc31_phone_masked_for_visitors(client, db):
    join(client)
    db("UPDATE users SET phone = '010-1234-5678' WHERE email = %s", WORKER)
    phone = lambda: next(u["phone"] for u in client.get("/api/worker_status_list").json()["users"]
                         if u["email"] == WORKER)
    client.get("/guest_login")
    assert phone() == "010-****-5678"
    for page in ("/tables", "/index", "/daily_report"):
        assert "010-1234-5678" not in client.get(page).text
    client.cookies.clear()
    as_admin(client, db)
    assert phone() == "010-1234-5678"
