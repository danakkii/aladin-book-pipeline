"""tag_runs → book_cards (AI-ready 계층). 추천이 실제로 읽는 책 한 권 한 행.

책마다 쓸 태그를 고르는 규칙 (단순하게):
  - 소개가 있으면 L2 태그, 없으면 L1 태그를 쓴다
  - 회차가 여러 번이면 분위기, KDC 추정, 대상, 난이도는 다수결, 주제는 2회 이상 나온 것(없으면 1회차),
    요약은 1회차
  - 태그 상태: L2 = 확정, L1 = 보류 (보류는 추천 점수에 낮은 가중치)
    ※ 3회 일관성을 확정 기준으로 쓸지는 eval_tags 결과를 보고 정한다. 지금은 입력 수준만으로 나눈다
임베딩 입력 텍스트(embed_text)도 여기서 만든다: 제목 + 요약 + 주제 + 분위기 (책 소개 원문은 넣지 않음)

사용:
    python -m pipeline.build_cards
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from pipeline.common import connect
from pipeline.tag_books import DEFAULT_MODEL, PROMPT_VERSION

DDL = """
CREATE OR REPLACE TABLE book_cards (
    book_id       VARCHAR PRIMARY KEY,
    book_source   VARCHAR,        -- new | popular
    title         VARCHAR,
    authors       VARCHAR,
    kdc           VARCHAR,        -- 정보나루 원천 (분야 매칭에 사용)
    kdc_class     VARCHAR,
    input_level   VARCHAR,        -- 태그를 만든 입력 수준
    tag_status    VARCHAR,        -- 확정 | 보류
    runs          INTEGER,        -- 다수결에 쓴 회차 수
    mood_votes    INTEGER,        -- 대표 분위기가 나온 회차 수
    moods         VARCHAR[],
    topics        VARCHAR[],
    audience      VARCHAR,
    difficulty    VARCHAR,
    summary       VARCHAR,
    embed_text    VARCHAR,
    card_hash     VARCHAR,        -- embed_text 가 바뀌면 임베딩 재계산
    model         VARCHAR,
    prompt_version VARCHAR
);
"""


def majority(values):
    c = Counter(v for v in values if v is not None)
    return c.most_common(1)[0] if c else (None, 0)


def build_card(book: dict, runs: list[dict]) -> dict:
    moods_first = [r["moods"][0] for r in runs]
    top_mood, votes = majority(moods_first)
    second = majority([m for r in runs for m in r["moods"][1:] if m != top_mood])[0]
    topic_counts = Counter(t for r in runs for t in r["topics"])
    topics = [t for t, n in topic_counts.most_common() if n >= 2] or runs[0]["topics"]
    moods = [top_mood] + ([second] if second else [])
    summary = runs[0]["summary"]
    embed_text = " | ".join([book["title"], summary, ", ".join(topics[:5]), ", ".join(moods)])
    return {
        "moods": moods, "topics": topics[:5], "summary": summary,
        "audience": majority(r["audience"] for r in runs)[0],
        "difficulty": majority(r["difficulty"] for r in runs)[0],
        "runs": len(runs), "mood_votes": votes,
        "embed_text": embed_text,
        "card_hash": hashlib.sha256(embed_text.encode()).hexdigest()[:16],
    }


def run(model: str = DEFAULT_MODEL) -> None:
    con = connect()
    con.execute(DDL)
    books = {r[0]: dict(zip(["book_id", "book_source", "title", "authors", "kdc", "kdc_class", "has_l2"], r))
             for r in con.execute("""SELECT book_id, book_source, title, authors, kdc, kdc_class, input_level = 'L2'
                                     FROM clean_books WHERE has_detail""").fetchall()}
    tags = con.execute("""SELECT book_id, input_level, parsed FROM tag_runs
                          WHERE valid AND model = ? AND prompt_version = ?""", [model, PROMPT_VERSION]).fetchall()
    by = {}
    for bid, lv, parsed in tags:
        by.setdefault((bid, lv), []).append(json.loads(parsed))

    rows, missing = [], 0
    for bid, b in books.items():
        level = "L2" if b["has_l2"] and (bid, "L2") in by else "L1"
        runs = by.get((bid, level))
        if not runs:
            missing += 1
            continue
        c = build_card(b, runs)
        rows.append([bid, b["book_source"], b["title"], b["authors"], b["kdc"], b["kdc_class"], level,
                     "확정" if level == "L2" else "보류", c["runs"], c["mood_votes"], c["moods"], c["topics"],
                     c["audience"], c["difficulty"], c["summary"], c["embed_text"], c["card_hash"],
                     model, PROMPT_VERSION])
    if rows:
        con.executemany(f"INSERT INTO book_cards VALUES ({', '.join(['?'] * 19)})", rows)
    print(f"[cards] {len(rows)}권 카드 생성, 태그 없는 책 {missing}권")
    print(con.sql("SELECT book_source, input_level, tag_status, count(*) n FROM book_cards GROUP BY ALL ORDER BY ALL"))
    con.close()


if __name__ == "__main__":
    run()
