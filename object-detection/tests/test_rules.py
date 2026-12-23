"""AI 판정 규칙 시험. 번호는 docs/10_테스트_명세서.md 의 시험 번호와 같다.

모델이 낸 값(관절 위치, 유사도)을 직접 만들어 넣고 규칙이 내린 결론을 확인한다.
모델 자체의 정확도를 재는 시험은 아니다.
"""
import numpy as np
import pytest

FRAME_H = 720
STEP = 0.15      # 자세 분석 간격(초)


def feed_pose(track, frames):
    """(자세, 코 높이, 몸통 높이)를 시간 순서대로 넣고 확정된 사건을 모은다."""
    events = []
    for i, (state, nose_y, body_y) in enumerate(frames):
        now = 100.0 + i * STEP
        event = track.process_pose_result({
            "state": state, "tilt": 70 if state != "정상" else 5, "g_nose_y": nose_y,
            "g_body_cy": body_y, "valid": True, "req_time": now}, FRAME_H, now)
        if event:
            events.append(event)
    return events


@pytest.fixture
def track(rules):
    return rules.Track(1, (100, 100, 60, 60), 100.0)


# ── 이상 자세 (FR-2.3) ──────────────────────────────────────
def test_rt01_head_bow_is_not_a_fall(track):
    """고개만 숙이면 코는 빠르게 내려가지만 몸통은 그대로다."""
    assert feed_pose(track, [("정상", y, 400) for y in (200, 200, 260, 330, 400, 400)]) == []


def test_rt02_head_and_body_dropping_is_a_fall(track):
    frames = [("정상", 200, 350), ("정상", 200, 350), ("정상", 280, 430), ("정상", 380, 530)]
    assert feed_pose(track, frames) == ["떨어짐"]


def test_rt03_slow_crouch_is_not_a_fall(track):
    frames = [("정상", 200 + 15 * i, 350 + 12 * i) for i in range(12)]
    assert feed_pose(track, frames) == []


@pytest.mark.parametrize("state", ["쓰러짐", "넘어짐"])
def test_rt04_lying_is_confirmed_once(track, state):
    """5회, 0.7초 이상 이어지면 확정하고 같은 상태로는 다시 알리지 않는다."""
    assert feed_pose(track, [(state, 500, 520)] * 10) == [state]


def test_rt05_short_bend_is_ignored(track):
    frames = [("정상", 300, 400)] * 4 + [("넘어짐", 300, 400)] * 3 + [("정상", 300, 400)] * 4
    assert feed_pose(track, frames) == []


def test_rt06_flickering_pose_is_ignored(track):
    """정상과 이상이 번갈아 나오면 60% 조건을 채우지 못한다."""
    assert feed_pose(track, [("정상", 300, 400), ("쓰러짐", 300, 400)] * 8) == []


# ── 안전모 미착용 (FR-2.2) ──────────────────────────────────
@pytest.mark.parametrize("size,no_helmet,expected", [
    (60, 4, False), (60, 5, True),      # 근거리: 5회부터
    (30, 3, False), (30, 4, True)])     # 원거리(40px 미만): 4회부터
def test_rt07_violation_needs_repeated_result(rules, size, no_helmet, expected):
    track = rules.Track(1, (0, 0, size, size), 0.0)
    for worn in [True] * 4 + [False] * no_helmet:
        track.update_helmet(worn)
    assert track.is_violation() is expected


def test_rt08_old_results_are_forgotten(rules):
    """안전모를 다시 쓰면 최근 12회에서 밀려나 위반이 풀린다."""
    track = rules.Track(1, (0, 0, 60, 60), 0.0)
    for worn in [False] * 6 + [True] * 12:
        track.update_helmet(worn)
    assert not track.is_violation()


# ── 얼굴 식별 (FR-1.6, FR-1.7) ──────────────────────────────
def person(name, similarity, thr=0.45):
    """기준 얼굴 [1, 0, 0]과 유사도가 similarity 인 등록 임베딩 3개를 가진 사람."""
    vec = np.array([similarity, np.sqrt(1 - similarity ** 2), 0.0], dtype=np.float32)
    return {"name": name, "features": [vec] * 3, "self_sim_lower": thr}


FACE = np.array([1.0, 0.0, 0.0], dtype=np.float32)


@pytest.mark.parametrize("people,expected", [
    ([person("홍길동", 0.70), person("김철수", 0.20)], "홍길동"),   # 기준을 넘고 2위와 차이가 큼
    ([person("홍길동", 0.60), person("김철수", 0.57)], "unknown"),  # 두 사람이 비슷함
    ([person("홍길동", 0.35), person("김철수", 0.10)], "unknown"),  # 누구와도 닮지 않음
    ([], "unknown")])                                               # 등록된 사람이 없음
def test_rt09_match_needs_score_and_margin(rules, people, expected):
    assert rules.match_face(FACE, people)[0] == expected


def test_rt10_threshold_differs_by_person(rules):
    """같은 점수라도 개인 기준값이 높은 사람은 채택하지 않는다."""
    others = person("김철수", 0.46)
    assert rules.match_face(FACE, [person("홍길동", 0.60, thr=0.45), others])[0] == "홍길동"
    assert rules.match_face(FACE, [person("홍길동", 0.60, thr=0.65), others])[0] == "unknown"


def test_rt15_clear_winner_gets_small_bonus(rules):
    """기준에 조금 못 미쳐도 2위와 크게 벌어지면 인정한다. 원거리에서 점수가 낮아지는 것을 보완."""
    assert rules.match_face(FACE, [person("홍길동", 0.60, thr=0.65), person("김철수", 0.20)])[0] == "홍길동"
    assert rules.match_face(FACE, [person("홍길동", 0.50, thr=0.65), person("김철수", 0.20)])[0] == "unknown"


def vote(track, *names, score=0.60, start=100.0, step=0.3):
    for i, name in enumerate(names):
        track.add_vote(name, score, margin=0.12, now=start + i * step)
    return track.get_majority_vote({"홍길동": 0.45, "김철수": 0.45})[0]


def test_rt11_name_is_decided_by_votes(rules):
    new = lambda: rules.Track(1, (0, 0, 60, 60), 0.0)
    assert vote(new(), "홍길동") is None                                # 한 번으로는 확정하지 않음
    assert vote(new(), "홍길동", "홍길동", "홍길동") == "홍길동"
    assert vote(new(), "홍길동", "김철수", "홍길동", "김철수") is None   # 의견이 갈림


def test_rt12_votes_expire(rules):
    """8초가 지난 결과는 투표에서 빠진다."""
    track = rules.Track(1, (0, 0, 60, 60), 0.0)
    vote(track, "홍길동", "홍길동")
    assert vote(track, "김철수", start=120.0) is None
    assert len(track.vote_history) == 1


# ── 반복 기록과 전송 제한 (NFR-4) ───────────────────────────
def test_rt13_same_person_logged_every_180s(rules):
    guard = rules.ViolationCooldownGuard()
    results = [guard.try_acquire("홍길동", None, (0, 0, 60, 60), t) for t in (1000, 1100, 1179, 1181)]
    assert results == [True, False, False, True]
    assert guard.try_acquire("김철수", None, (0, 0, 60, 60), 1100)


def test_rt14_different_danger_is_sent_immediately(rules):
    """안전모 미착용 직후에 쓰러져도 두 사건을 모두 보낸다. 같은 종류만 30초 동안 막는다."""
    for vtype in ("안전모 미착용", "쓰러짐", "안전모 미착용", "쓰러짐"):
        rules.notify_main_server("홍길동", vtype, "", track_id=1)
    q = rules.ns["_notify_queue"]
    assert [q.get_nowait()["type"] for _ in range(q.qsize())] == ["안전모 미착용", "쓰러짐"]
