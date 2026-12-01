"""공통: 경로, 환경변수, DuckDB 연결, 스키마, HTTP 재시도."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import requests

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "local" / "books.duckdb"


def load_env() -> None:
    """.env 를 os.environ 에 올린다 (이미 있는 값은 덮어쓰지 않음)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def require_env(name: str) -> str:
    load_env()
    val = os.environ.get(name)
    if not val:
        raise SystemExit(f"{name} 가 .env 에 없습니다.")
    return val


def data_go_kr_key() -> str:
    """data.go.kr 키는 Encoding 버전(%포함)으로 복사되는 경우가 많다. requests 가 다시 인코딩하므로 풀어서 쓴다."""
    from urllib.parse import unquote
    return unquote(require_env("DATA_GO_KR_KEY"))


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


SCHEMA = """
-- 원본 계층: API 응답을 요청 단위로 그대로 저장. 재처리는 항상 여기서 시작한다.
CREATE SEQUENCE IF NOT EXISTS raw_seq;
CREATE TABLE IF NOT EXISTS raw_responses (
    raw_id      BIGINT DEFAULT nextval('raw_seq') PRIMARY KEY,
    source      VARCHAR NOT NULL,      -- new_arrivals | librarian_picks | lod_isbn | lod_title
    run_id      VARCHAR NOT NULL,      -- 한 번의 실행 단위
    request     JSON NOT NULL,         -- 키를 뺀 요청 파라미터
    fetched_at  TIMESTAMPTZ NOT NULL,
    elapsed_s   DOUBLE,
    body        JSON                   -- 응답 원문
);

-- 수집 실행 이력: 언제, 무엇을, 몇 건, 성공 여부. 증분 수집 워터마크도 여기서 읽는다.
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id      VARCHAR PRIMARY KEY,
    source      VARCHAR NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    status      VARCHAR,               -- ok | failed
    pages       INTEGER,
    items       INTEGER,
    watermark   VARCHAR,               -- new_arrivals: 이번 실행에서 본 최대 ISSUED_DATE
    note        VARCHAR
);
"""


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


def save_raw(con, source: str, run_id: str, request: dict, body, elapsed_s: float) -> None:
    con.execute(
        "INSERT INTO raw_responses (source, run_id, request, fetched_at, elapsed_s, body) VALUES (?, ?, ?, ?, ?, ?)",
        [source, run_id, json.dumps(request, ensure_ascii=False), now_utc(), elapsed_s,
         json.dumps(body, ensure_ascii=False) if body is not None else None],
    )


SECRET_PARAMS = ("authKey", "serviceKey", "key", "cert_key")


def redact(text: str, params: dict) -> str:
    """오류 메시지, 로그에 인증키가 남지 않도록 값 자체와 URL 인코딩된 값을 가린다."""
    from urllib.parse import quote_plus
    for k in SECRET_PARAMS:
        v = params.get(k)
        if v:
            text = text.replace(str(v), "***").replace(quote_plus(str(v)), "***")
    return text


def http_get_json(url: str, params: dict, timeout: float = 180, retries: int = 3,
                  headers: dict | None = None) -> tuple[dict, float]:
    """느리고 가끔 실패하는 공공 API용 GET. 지수 백오프로 재시도.
    headers 를 안 주면 기본 헤더만 보낸다 (정보나루는 Accept: application/json 에 406 을 돌려줌)."""
    last_err = None
    for attempt in range(1, retries + 1):
        t0 = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=headers)
            r.raise_for_status()
            return r.json(), time.monotonic() - t0
        except (requests.RequestException, ValueError) as e:
            last_err = redact(f"{type(e).__name__}: {e}", params)
            wait = 5 * 2 ** (attempt - 1)
            print(f"  ! 시도 {attempt}/{retries} 실패 ({last_err[:160]}), {wait}s 후 재시도", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"요청 실패: {url} ({last_err})")


def new_run_id(source: str) -> str:
    return f"{source}-{now_utc():%Y%m%dT%H%M%S}"
