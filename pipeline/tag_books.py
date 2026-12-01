"""LLM 태깅 → tag_runs (AI-ready 계층의 입력).

책 카드(입력)를 입력 수준별로 만든다 (데이터는 정보나루 clean_books):
  L1 = 제목, 저자, 출판사, 발행연도   (책 소개 없음 = 정보나루에 소개가 아직 없는 신간 상황)
  L2 = L1 + 책 소개
KDC는 입력에서 뺀다. LLM이 추정한 대분류(kdc_class_guess)를 실제 KDC와 대조하는 정답 지표로 쓰기 때문.
정보나루 키워드(keywordList)도 입력에 넣지 않는다. 주제 태그의 정답 대조용이다.

같은 카드를 여러 번(--runs) 태깅해 일관성(1회 / 3회 중 2회 / 3회 모두)을 실험한다.
모든 호출은 원문 응답, 파싱 결과, 형식 검사 결과, 토큰 수, 지연 시간과 함께 저장한다.
이미 같은 (책, 입력 수준, 회차, 모델, 프롬프트 버전, 카드 해시)가 있으면 건너뛴다 → 변경분만 처리.

사용:
    python -m pipeline.tag_books --source catalog --level both --limit 20 --runs 3
    python -m pipeline.tag_books --source new --level L1 --limit 50 --runs 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

from pipeline.common import connect, load_env, now_utc

PROMPT_VERSION = "v1"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

MOODS = {
    "위로": "지친 마음을 다독이는",
    "유쾌": "가볍게 웃으며 읽는",
    "몰입": "손에서 놓기 힘든 긴장감",
    "사색": "생각할 거리를 남기는",
    "설렘": "사랑과 관계의 감정",
    "여운": "슬프거나 오래 남는",
    "배움": "새로운 지식을 쉽게 얻는",
    "동기부여": "행동하게 만드는",
}
AUDIENCES = ["어린이", "청소년", "일반", "전문가"]
DIFFICULTIES = ["쉬움", "보통", "어려움"]
KDC_CLASSES = {
    "0": "총류", "1": "철학", "2": "종교", "3": "사회과학", "4": "자연과학",
    "5": "기술과학", "6": "예술", "7": "언어", "8": "문학", "9": "역사",
}

SYSTEM = f"""당신은 도서관 메타데이터 편집자다. 주어진 책 카드만 근거로 추천용 태그를 만든다.
카드에 없는 사실을 지어내지 않는다. 근거가 약하면 confidence 를 낮게 준다.

분위기(moods)는 아래 목록에서만 1~2개 고른다:
{chr(10).join(f"- {k}: {v}" for k, v in MOODS.items())}

kdc_class_guess 는 한국십진분류 대분류 한 자리 숫자다:
{", ".join(f"{k}={v}" for k, v in KDC_CLASSES.items())}

출력 규칙:
- topics: 이 책의 주제 키워드 3~5개 (명사구, 각 15자 이내)
- audience: {AUDIENCES} 중 하나
- difficulty: {DIFFICULTIES} 중 하나
- summary: 한국어 한 문장, 60자 이내, 홍보 문구 말투 금지
- confidence: 0~1, 카드 정보만으로 태그가 얼마나 확실한지
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5},
        "moods": {"type": "array", "items": {"type": "string", "enum": list(MOODS)}, "minItems": 1, "maxItems": 2},
        "audience": {"type": "string", "enum": AUDIENCES},
        "difficulty": {"type": "string", "enum": DIFFICULTIES},
        "summary": {"type": "string"},
        "kdc_class_guess": {"type": "string", "enum": list(KDC_CLASSES)},
        "confidence": {"type": "number"},
    },
    "required": ["topics", "moods", "audience", "difficulty", "summary", "kdc_class_guess", "confidence"],
}

DDL = """
CREATE TABLE IF NOT EXISTS tag_runs (
    book_id         VARCHAR NOT NULL,
    input_level     VARCHAR NOT NULL,   -- L1 | L2
    run_no          INTEGER NOT NULL,
    model           VARCHAR NOT NULL,
    prompt_version  VARCHAR NOT NULL,
    card_hash       VARCHAR NOT NULL,   -- 입력 카드가 바뀌면 다시 태깅
    requested_at    TIMESTAMPTZ NOT NULL,
    latency_s       DOUBLE,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    raw_text        VARCHAR,
    parsed          JSON,
    valid           BOOLEAN,            -- 형식 검사 통과 여부
    errors          VARCHAR[],
    PRIMARY KEY (book_id, input_level, run_no, model, prompt_version, card_hash)
);
"""


def build_card(row: dict, level: str) -> str:
    lines = [
        f"제목: {row['title']}",
        f"저자: {row['authors'] or '-'}",
        f"출판사: {row['publisher'] or '-'}",
        f"발행연도: {row['publication_year'] or '-'}",
    ]
    if level == "L2":
        lines.append(f"책 소개: {(row['description'] or '')[:1500]}")
    return "\n".join(lines)


def validate(obj) -> list[str]:
    """형식 검사: 스키마와 허용 값. 구조화 출력을 써도 모델이 어기는 경우를 잡는다."""
    errs = []
    if not isinstance(obj, dict):
        return ["not_object"]
    t = obj.get("topics")
    if not isinstance(t, list) or not 3 <= len(t) <= 5:
        errs.append("topics_count")
    m = obj.get("moods")
    if not isinstance(m, list) or not 1 <= len(m) <= 2:
        errs.append("moods_count")
    elif any(x not in MOODS for x in m):
        errs.append("moods_value")
    if obj.get("audience") not in AUDIENCES:
        errs.append("audience_value")
    if obj.get("difficulty") not in DIFFICULTIES:
        errs.append("difficulty_value")
    if obj.get("kdc_class_guess") not in KDC_CLASSES:
        errs.append("kdc_value")
    s = obj.get("summary")
    if not isinstance(s, str) or not s.strip():
        errs.append("summary_missing")
    elif len(s) > 80:
        errs.append("summary_too_long")
    c = obj.get("confidence")
    if not isinstance(c, (int, float)) or not 0 <= c <= 1:
        errs.append("confidence_range")
    return errs


def select_books(con, source: str, limit: int) -> list[dict]:
    sources = {"catalog": ["popular"], "new": ["new"], "all": ["popular", "new"]}[source]
    # 상세를 받은 책만, KDC 정답이 있는 책만. 해시 순서라 --limit 을 늘려도 앞 표본이 유지된다
    cur = con.execute("""
        SELECT book_id, title, authors, publisher, publication_year, description, input_level
        FROM clean_books
        WHERE list_contains(?, book_source) AND has_detail AND kdc IS NOT NULL
        ORDER BY hash(book_id) LIMIT ?""", [sources, limit])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


class Gemini:
    def __init__(self, model: str, rpm: int):
        from google import genai
        from google.genai import types
        load_env()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.types = types
        self.model = model
        self.min_interval = 60.0 / rpm
        self._last = 0.0

    def tag(self, card: str) -> tuple[str, int | None, int | None, float]:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        cfg = self.types.GenerateContentConfig(
            system_instruction=SYSTEM,
            response_mime_type="application/json",
            response_json_schema=RESPONSE_SCHEMA,
            temperature=1.0,   # 일관성 실험이므로 기본 샘플링 유지
        )
        for attempt in range(1, 5):
            t0 = time.monotonic()
            self._last = t0
            try:
                r = self.client.models.generate_content(model=self.model, contents=card, config=cfg)
                u = r.usage_metadata
                return r.text or "", u.prompt_token_count, u.candidates_token_count, time.monotonic() - t0
            except Exception as e:  # 429/503 은 잠시 후 재시도
                msg = str(e)
                if attempt == 4 or not any(code in msg for code in ("429", "503", "500")):
                    raise
                print(f"  ! {msg[:80]} → {10 * attempt}s 후 재시도", flush=True)
                time.sleep(10 * attempt)


def run(source: str, level: str, limit: int, runs: int, model: str, rpm: int) -> None:
    con = connect()
    con.execute(DDL)
    books = select_books(con, source, limit)
    levels = ["L1", "L2"] if level == "both" else [level]
    llm = Gemini(model, rpm)
    done = skipped = failed = 0
    for b in books:
        for lv in levels:
            if lv == "L2" and b["input_level"] != "L2":
                continue  # 소개가 없는 책은 L2 카드를 만들 수 없음
            card = build_card(b, lv)
            card_hash = hashlib.sha256(card.encode()).hexdigest()[:16]
            for run_no in range(1, runs + 1):
                key = [b["book_id"], lv, run_no, model, PROMPT_VERSION, card_hash]
                exists = con.execute("""SELECT 1 FROM tag_runs WHERE book_id=? AND input_level=? AND run_no=?
                    AND model=? AND prompt_version=? AND card_hash=?""", key).fetchone()
                if exists:
                    skipped += 1
                    continue
                requested_at = now_utc()
                try:
                    text, tin, tout, lat = llm.tag(card)
                    try:
                        parsed = json.loads(text)
                        errs = validate(parsed)
                    except json.JSONDecodeError:
                        parsed, errs = None, ["json_parse"]
                except Exception as e:
                    text, tin, tout, lat, parsed, errs = str(e)[:500], None, None, None, None, ["api_error"]
                    failed += 1
                con.execute("INSERT INTO tag_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            [*key[:5], card_hash, requested_at, lat, tin, tout, text,
                             json.dumps(parsed, ensure_ascii=False) if parsed is not None else None,
                             not errs, errs])
                done += 1
        print(f"  {b['book_id']} {b['title'][:24]} 완료 (호출 {done}, 건너뜀 {skipped}, 실패 {failed})", flush=True)
    print(f"[tag] 호출 {done}, 건너뜀 {skipped}, API 실패 {failed}")
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["catalog", "new", "all"], default="catalog")
    ap.add_argument("--level", choices=["L1", "L2", "both"], default="both")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    ap.add_argument("--rpm", type=int, default=12, help="분당 최대 호출 수 (무료 등급 한도 대비)")
    args = ap.parse_args()
    run(args.source, args.level, args.limit, args.runs, args.model, args.rpm)


if __name__ == "__main__":
    main()
