# 06. API 명세

[← 문서 목록](README.md)

`server-web/main.py`와 `object-detection/realtime.py`의 코드를 기준으로 정리했습니다.

## 웹·API 서버 (`:8080`)

### 앱이 쓰는 API

| 메서드 | 경로 | 역할 |
|---|---|---|
| POST | `/register` | 회원가입과 얼굴 영상 등록 (multipart) |
| POST | `/api/login` | 로그인과 출근 처리. `is_checkin`이 참이면 출근구역 진입 처리 |
| POST | `/api/logout` | 로그아웃, 지도에서 제외 |
| POST | `/api/send_location` | 위치 저장, 구역 알림과 대기 알림 반환 |
| GET | `/api/poll_alerts` | 대기 중인 영상 위반 알림만 조회 |
| POST | `/api/send_heart_rate` | 심박 상태 전송 |
| POST | `/api/emergency_sos` | 충격·음성 긴급 상황 |
| POST | `/api/stt_alert` | 음성 구조 요청 (WAV 파일) |
| POST | `/api/send_iot_data` | 온습도 전송 |

#### `POST /api/send_location`

```json
{ "email": "worker1@test.com", "lat": 37.2121, "lon": 126.9523, "sensor_type": "GPS" }
```

`alt`(고도)는 선택 항목입니다. 응답은 위험구역에 **들어온 순간**의 예시입니다.

```json
{
  "success": true,
  "message": "위치 저장 완료",
  "zone_alert": {
    "zone_name": "위험구역 #1",
    "zone_type": "danger",
    "action": "enter",
    "message": "⚠️ 위험구역 '위험구역 #1'에 진입했습니다. 즉시 안전 조치를 취하세요!"
  },
  "danger_zone": "위험구역 #1",
  "helmet_alert": null
}
```

| 필드 | 뜻 |
|---|---|
| `zone_alert` | 들어오거나(`enter`) 나갈 때(`exit`)만 값이 있음 |
| `danger_zone` | 지금 있는 위험구역의 이름. 머무는 동안 계속 유지되고 밖이면 `null` |
| `helmet_alert` | 최근 120초 안의 영상 위반 알림 중 가장 최근 한 건과 건수(`count`). 한 번 전달하면 비워짐 |

#### `POST /api/send_heart_rate`

```json
{ "email": "worker1@test.com", "bpm": 128, "avg_bpm": 96, "status": "TOO_HIGH" }
```

| `status` | 앱의 분류 기준 |
|---|---|
| `TOO_LOW` | 50 bpm 미만 |
| `NORMAL` | 50\~100 bpm |
| `HIGH` | 100 초과 120 이하 |
| `TOO_HIGH` | 120 bpm 초과 |

모니터링용 구분이며 의학적 진단 기준이 아닙니다.

#### `POST /api/emergency_sos`

```json
{ "email": "worker1@test.com", "emergency_type": "IMPACT", "message": "안전모 강한 충격 감지" }
```

`emergency_type`은 `IMPACT`(충격) 또는 `VOICE_SOS`(음성)입니다. 최근 1분 안에 같은 작업자의 안전모 미착용 기록이 있으면 `IMPACT`는 기록하지 않습니다.

#### `POST /api/stt_alert`

`email`, `lat`, `lon`, `audio`(WAV)를 multipart로 보냅니다. 인식한 문장에 "살려", "도와", "구해" 같은 단어가 있으면 `is_sos`가 `true`가 됩니다.

```json
{ "success": true, "is_sos": true, "message": "살려주세요" }
```

#### `POST /api/send_iot_data`

```json
{ "email": "worker1@test.com", "temperature": 36.0, "humidity": 70.0, "heat_alert": true }
```

값을 저장하고 대시보드에 표시합니다. `heat_alert`가 참으로 바뀔 때만 경고 이력에 남깁니다.

### 영상 분석 서버가 쓰는 API

| 메서드 | 경로 | 역할 |
|---|---|---|
| POST | `/api/violation` | 사건 저장, 식별된 작업자면 대기 알림 추가 |
| POST | `/api/void_violation` | 나중에 이름이 확정된 미식별 기록 정리. 추적 번호(`track_id`)가 같은 기록만 삭제 |

```json
{ "name": "홍길동", "type": "안전모 미착용", "image_url": "/evidence/...", "track_id": 3 }
```

### 관제 화면이 쓰는 API

개인정보가 담긴 조회는 웹에 접속한 상태(방문자 포함)에서만 응답하며, 관리자가 아니면 전화번호 가운데를 가립니다.

| 메서드 | 경로 | 역할 |
|---|---|---|
| GET | `/api/worker_status_list` | 작업자 상태와 심박 상태 |
| GET | `/api/worker_logs/{email}` | 작업자의 당일 사건 |
| GET | `/api/worker_detail/{email}` | 작업자 상세 정보와 출근 현황 |
| GET | `/api/get_recent_logs` | 최근 5분 위치 (지도 마커) |
| GET | `/api/active_workers` | 출근 중인 작업자의 최신 위치 |
| GET | `/api/get_violations` | 오늘의 사건 (최대 300건) |
| GET | `/api/download_violations` | 사건 이력 CSV |
| GET | `/api/emergency_events` | 오늘의 긴급 사건 (최대 50건) |
| GET · POST | `/api/zones` | 구역 조회 · 저장 (저장은 관리자만) |
| POST | `/api/construction_zone` | 공사구역 상세 저장 (관리자만) |
| GET | `/api/construction_zone/{zone_name}` | 공사구역 상세 조회 |
| GET | `/api/construction_zones` | 공사구역 전체 조회 |
| POST | `/api/update_worker_status` | 작업자 상태 변경 (긴급 상태는 바꾸지 않음) |
| POST | `/api/emergency/resolve` | 긴급 상황 확인 완료 (관리자만) |
| POST | `/api/admin/reset_password` | 임시 비밀번호 발급 (관리자만) |
| GET | `/api/email_name_map` | 이메일과 이름 대응표 |
| GET | `/api/weather` | 현재 날씨 (60초 캐시) |
| POST | `/api/data` | 외부 장치의 위치·센서값 수신 |
| GET | `/video_feed` | 분석 영상 중계 (MJPEG) |
| GET | `/violations`, `/stats` | 분석 서버의 위반 목록, 통계 |

`POST /api/zones`는 기존 구역을 모두 지우고 보낸 목록으로 바꿉니다. 구역 종류는 `DANGER`, `CONSTRUCTION`, `SAFE`, `ATTENDANCE`입니다.

### 화면 주소

| 경로 | 화면 |
|---|---|
| `/login`, `/register` | 로그인, 작업자 등록 |
| `/index` | 통합 대시보드 |
| `/map` | 현장 지도와 구역 설정 |
| `/live` | 실시간 영상 |
| `/charts` | 안전 경고 현황 |
| `/tables` | 작업자 명단 |
| `/daily_report` | 일일 결산 |
| `/mypage` | 내 정보 |

## 영상 분석 서버 (`:8000`)

| 메서드 | 경로 | 역할 |
|---|---|---|
| GET | `/video_feed` | 분석 결과를 그린 영상 (MJPEG, 640×360, 15 fps) |
| GET | `/violations` | 실행 중 감지한 위반 목록 |
| GET | `/stats` | 처리 상태 |
| GET | `/face_db_status` | 등록 인물 상태 |
| GET | `/cooldown_status` | 반복 기록 제한 상태 |
