"""자연어 요청 → 추천 5권. DuckDB는 읽기 전용으로만 연다.

1. 요청 해석 (Gemini, 책 태그와 같은 목록): 분위기 0~2개, KDC 대분류 0~2개, 검색용 문장
2. 질의 임베딩 (RETRIEVAL_QUERY)
3. 점수 = 코사인 유사도
         + W_MOOD  (분위기가 하나라도 겹치면)
         + W_KDC   (KDC 대분류가 맞으면)
         - P_HOLD  (태그 상태가 보류 = 소개 없이 만든 태그)
   가중치는 단순 상수. 평가(eval_recommend)에서 바꿔 보며 고른다.

사용:
    python -m pipeline.recommend "요즘 지쳐서 위로가 되는 에세이"
"""
from __future__ import annotations

import json
import time
import os
import sys

from pipeline.common import connect, load_env
from pipeline.embed_cards import DIM, EMBED_MODEL, embed
from pipeline.tag_books import DEFAULT_MODEL, KDC_CLASSES, MOODS

W_MOOD, W_KDC, P_HOLD = 0.10, 0.05, 0.03

QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "moods": {"type": "array", "items": {"type": "string", "enum": list(MOODS)}, "maxItems": 2},
        "kdc_classes": {"type": "array", "items": {"type": "string", "enum": list(KDC_CLASSES)}, "maxItems": 2},
        "search_text": {"type": "string"},
    },
    "required": ["moods", "kdc_classes", "search_text"],
}
QUERY_SYSTEM = f"""사용자의 책 추천 요청을 검색 조건으로 바꾼다.
moods: 요청에 드러난 분위기만 (없으면 빈 목록). 목록: {", ".join(f"{k}({v})" for k, v in MOODS.items())}
kdc_classes: 요청이 분야를 분명히 말할 때만 (없으면 빈 목록). {", ".join(f"{k}={v}" for k, v in KDC_CLASSES.items())}
  예: 에세이, 소설, 시 → 8 / 경제, 사회 → 3 / 과학 → 4 / 역사 → 9 / 자기계발 → 1 또는 3
search_text: 책 카드(제목 | 요약 | 주제 | 분위기)와 비교할 한 문장"""


def parse_query(q: str) -> dict:
    from google import genai
    from google.genai import types
    load_env()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cfg = types.GenerateContentConfig(system_instruction=QUERY_SYSTEM, response_mime_type="application/json",
                                      response_json_schema=QUERY_SCHEMA, temperature=0)
    for attempt in range(1, 5):   # 무료 등급: 모델별 분당 15회 한도, 503 혼잡
        try:
            r = client.models.generate_content(model=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
                                               contents=q, config=cfg)
            return json.loads(r.text)
        except Exception as e:
            if attempt == 4 or not any(c in str(e) for c in ("429", "503", "500")):
                raise
            print(f"  ! {str(e)[:60]} → {20 * attempt}s 후 재시도", flush=True)
            time.sleep(20 * attempt)


def recommend(q: str, k: int = 5, parsed: dict | None = None,
              weights: tuple[float, float, float] = (W_MOOD, W_KDC, P_HOLD)) -> dict:
    """weights = (분위기 보너스, 분야 보너스, 보류 감점). (0, 0, 0)이면 임베딩 유사도만."""
    w_mood, w_kdc, p_hold = weights
    parsed = parsed or parse_query(q)
    qvec = embed([parsed["search_text"] or q], "RETRIEVAL_QUERY")[0]
    con = connect(read_only=True)
    rows = con.execute(f"""
        WITH s AS (
          SELECT c.book_id, c.title, c.authors, c.kdc_class, c.moods, c.summary, c.tag_status, c.book_source,
                 array_cosine_similarity(e.vec, ?::FLOAT[{DIM}]) AS sim,
                 len(list_intersect(c.moods, ?)) > 0 AS mood_hit,
                 list_contains(?, c.kdc_class)     AS kdc_hit
          FROM book_cards c JOIN book_embeddings e
            ON e.book_id = c.book_id AND e.card_hash = c.card_hash AND e.model = ?
        )
        SELECT *, sim + ? * mood_hit::INT + ? * kdc_hit::INT - ? * (tag_status = '보류')::INT AS score
        FROM s
        -- 1권, 2권처럼 ISBN만 다른 같은 책은 점수가 가장 높은 하나만 (제목에서 권차, 부제 앞까지 비교)
        QUALIFY row_number() OVER (
          PARTITION BY regexp_replace(split_part(split_part(title, ':', 1), '=', 1), '\\s*[0-9]+$', ''), authors
          ORDER BY score DESC) = 1
        ORDER BY score DESC LIMIT ?""",
        [qvec, parsed["moods"], parsed["kdc_classes"], EMBED_MODEL, w_mood, w_kdc, p_hold, k]).fetchall()
    cols = ["book_id", "title", "authors", "kdc_class", "moods", "summary", "tag_status", "book_source",
            "sim", "mood_hit", "kdc_hit", "score"]
    con.close()
    return {"query": q, "parsed": parsed, "results": [dict(zip(cols, r)) for r in rows]}


if __name__ == "__main__":
    out = recommend(" ".join(sys.argv[1:]) or "요즘 지쳐서 위로가 되는 에세이")
    print("해석:", out["parsed"])
    for i, r in enumerate(out["results"], 1):
        print(f"{i}. {r['title'][:30]} | {r['moods']} | KDC {r['kdc_class']} | {r['tag_status']} | "
              f"score {r['score']:.3f} (sim {r['sim']:.3f})")
