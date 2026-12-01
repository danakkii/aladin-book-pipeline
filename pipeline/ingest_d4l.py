"""도서관 정보나루 원본 수집 → raw_responses. 소스는 정보나루 하나.

세 가지 수집 단위:
  new      마포중앙도서관(111467) 신규 등록 (itemSrch).
           API가 startDt/endDt 를 무시하고 장서 전체를 reg_date 내림차순으로 주므로,
           직전 실행의 워터마크(최대 reg_date)보다 오래된 행이 나오는 페이지에서 멈춘다.
           첫 실행은 --days 일치만 받는다.
  popular  인기 대출 도서 (loanItemSrch), 최근 1년, 부가기호 0(교양) = 기존 카탈로그 기준선
  detail   책별 상세 (usageAnalysisList). 한 번 호출로 책 소개, KDC, 키워드, 함께 대출, 추천을 다 받는다.
           신간 후보(발행연도 >= --min-year)와 인기 도서만 조회. 이미 받은 책은 건너뛴다.
           --refresh-new 를 주면 키워드가 아직 없는 신간을 다시 받아 "키워드 생성 지연"을 관측한다.

사용:
    python -m pipeline.ingest_d4l new --days 30
    python -m pipeline.ingest_d4l popular
    python -m pipeline.ingest_d4l detail
    python -m pipeline.ingest_d4l detail --refresh-new
"""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

from pipeline.common import connect, http_get_json, new_run_id, now_utc, require_env, save_raw

BASE = "http://data4library.kr/api"
LIB_CODE = "111467"   # 마포중앙도서관
PAGE_SIZE = 500
THROTTLE_S = 0.15     # 정보나루 호출 간격


def call(endpoint: str, key: str, **params) -> tuple[dict, float]:
    body, elapsed = http_get_json(f"{BASE}/{endpoint}", {"authKey": key, "format": "json", **params}, timeout=60)
    err = body.get("response", {}).get("error")
    if err:
        raise RuntimeError(f"{endpoint} 오류: {err}")
    time.sleep(THROTTLE_S)
    return body, elapsed


class Run:
    """ingest_runs 에 실행 이력을 남기는 컨텍스트."""

    def __init__(self, con, source: str):
        self.con, self.source = con, source
        self.run_id = new_run_id(source)
        self.pages = self.items = 0
        self.watermark = None
        self.note = None

    def __enter__(self):
        self.con.execute("INSERT INTO ingest_runs (run_id, source, started_at, status) VALUES (?, ?, ?, 'running')",
                         [self.run_id, self.source, now_utc()])
        return self

    def __exit__(self, exc_type, exc, tb):
        status = "failed" if exc else "ok"
        note = str(exc)[:500] if exc else self.note
        self.con.execute("""UPDATE ingest_runs SET finished_at=?, status=?, pages=?, items=?, watermark=?, note=?
                            WHERE run_id=?""",
                         [now_utc(), status, self.pages, self.items, self.watermark, note, self.run_id])
        print(f"[{self.source}] {status}: 요청 {self.pages}, 건수 {self.items}, 워터마크 {self.watermark}")
        return False


def last_watermark(con, source: str) -> str | None:
    return con.execute("SELECT max(watermark) FROM ingest_runs WHERE source=? AND status='ok'", [source]).fetchone()[0]


def ingest_new(con, key: str, days: int) -> None:
    wm = last_watermark(con, "d4l_new")
    # 같은 날 늦게 반영된 책을 놓치지 않도록 워터마크 당일은 다시 받는다 (중복은 clean 에서 제거)
    stop_before = wm or (date.today() - timedelta(days=days)).isoformat()
    print(f"[d4l_new] reg_date >= {stop_before} 까지 수집 (직전 워터마크={wm})")
    with Run(con, "d4l_new") as run:
        page = 1
        while True:
            params = {"libCode": LIB_CODE, "type": "ALL", "pageNo": page, "pageSize": PAGE_SIZE}
            body, elapsed = call("itemSrch", key, **params)
            save_raw(con, "d4l_new", run.run_id, params, body, elapsed)
            docs = [d.get("doc", d) for d in body["response"].get("docs") or []]
            run.pages += 1
            run.items += len(docs)
            if not docs:
                break
            regs = [d.get("reg_date") or "" for d in docs]
            run.watermark = max([run.watermark or "", *regs])
            print(f"  page {page}: {len(docs)}건, reg_date {min(regs)}~{max(regs)}, {elapsed:.1f}s", flush=True)
            if min(regs) < stop_before:
                break
            page += 1


def ingest_popular(con, key: str) -> None:
    end = date.today() - timedelta(days=1)
    params = {"startDt": (end - timedelta(days=365)).isoformat(), "endDt": end.isoformat(),
              "addCode": "0", "pageNo": 1, "pageSize": PAGE_SIZE}
    with Run(con, "d4l_popular") as run:
        body, elapsed = call("loanItemSrch", key, **params)
        save_raw(con, "d4l_popular", run.run_id, params, body, elapsed)
        run.pages, run.items = 1, len(body["response"].get("docs") or [])


def detail_targets(con, min_year: int, refresh_new: bool) -> list[str]:
    """상세 조회 대상 ISBN. 원본에서 바로 뽑아 clean 단계에 의존하지 않는다."""
    new = con.execute("""
        WITH d AS (
          SELECT unnest(from_json(body->'response'->'docs', '["JSON"]')) AS x
          FROM raw_responses WHERE source = 'd4l_new')
        SELECT DISTINCT x->'doc'->>'isbn13' FROM d
        WHERE try_cast(x->'doc'->>'publication_year' AS INT) >= ?
          AND regexp_matches(x->'doc'->>'isbn13', '^(97889|97911)')   -- 국내 ISBN만
        """, [min_year]).fetchall()
    pop = con.execute("""
        WITH d AS (
          SELECT unnest(from_json(body->'response'->'docs', '["JSON"]')) AS x
          FROM raw_responses WHERE source = 'd4l_popular')
        SELECT DISTINCT x->'doc'->>'isbn13' FROM d""").fetchall()
    fetched = con.execute("""
        SELECT request->>'isbn13' AS isbn,
               bool_or(json_array_length(body->'response'->'keywords') > 0) AS has_kw
        FROM raw_responses WHERE source = 'd4l_detail' GROUP BY 1""").fetchall()
    done = {i for i, _ in fetched}
    no_kw = {i for i, kw in fetched if not kw}
    new_set = {r[0] for r in new}
    targets = (new_set | {r[0] for r in pop}) - done
    if refresh_new:
        targets |= new_set & no_kw   # 키워드가 아직 없는 신간은 다시 조회해 생성 시점을 관측
    return sorted(t for t in targets if t)


def ingest_detail(con, key: str, min_year: int, refresh_new: bool) -> None:
    targets = detail_targets(con, min_year, refresh_new)
    print(f"[d4l_detail] 조회 대상 {len(targets)}권")
    with Run(con, "d4l_detail") as run:
        for i, isbn in enumerate(targets, 1):
            params = {"isbn13": isbn}
            body, elapsed = call("usageAnalysisList", key, **params)
            save_raw(con, "d4l_detail", run.run_id, params, body, elapsed)
            run.pages += 1
            run.items += 1
            if i % 50 == 0:
                print(f"  {i}/{len(targets)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["new", "popular", "detail"])
    ap.add_argument("--days", type=int, default=30, help="new 첫 실행 시 수집 기간")
    ap.add_argument("--min-year", type=int, default=date.today().year, help="신간으로 볼 최소 발행연도")
    ap.add_argument("--refresh-new", action="store_true")
    args = ap.parse_args()
    key = require_env("LIBRARY_API_KEY")
    con = connect()
    try:
        if args.what == "new":
            ingest_new(con, key, args.days)
        elif args.what == "popular":
            ingest_popular(con, key)
        else:
            ingest_detail(con, key, args.min_year, args.refresh_new)
    finally:
        con.close()


if __name__ == "__main__":
    main()
