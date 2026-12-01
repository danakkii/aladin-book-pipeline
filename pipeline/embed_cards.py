"""book_cards.embed_text → book_embeddings (Gemini 임베딩, 768차원).

- 한 번에 여러 문서를 묶어 호출한다 (BATCH). 421권이면 5번 정도.
- card_hash 가 같은 임베딩이 이미 있으면 건너뛴다 → 카드가 바뀐 책만 다시 계산 (갱신 비용 실험)
- 질의 임베딩(task_type=RETRIEVAL_QUERY)은 recommend.py 가 같은 함수로 만든다

사용:
    python -m pipeline.embed_cards
"""
from __future__ import annotations

import os
import time

from pipeline.common import connect, load_env, now_utc

EMBED_MODEL = "gemini-embedding-001"
DIM = 768
BATCH = 100

DDL = f"""
CREATE TABLE IF NOT EXISTS book_embeddings (
    book_id     VARCHAR NOT NULL,
    card_hash   VARCHAR NOT NULL,
    model       VARCHAR NOT NULL,
    vec         FLOAT[{DIM}] NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (book_id, card_hash, model)
);
"""


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    from google import genai
    from google.genai import types
    load_env()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM)
    for attempt in range(1, 5):
        try:
            r = client.models.embed_content(model=EMBED_MODEL, contents=texts, config=cfg)
            return [e.values for e in r.embeddings]
        except Exception as e:  # 429/503 재시도
            if attempt == 4 or not any(c in str(e) for c in ("429", "503", "500")):
                raise
            print(f"  ! {str(e)[:80]} → {15 * attempt}s 후 재시도", flush=True)
            time.sleep(15 * attempt)


def run() -> None:
    con = connect()
    con.execute(DDL)
    todo = con.execute("""
        SELECT c.book_id, c.card_hash, c.embed_text FROM book_cards c
        LEFT JOIN book_embeddings e ON e.book_id = c.book_id AND e.card_hash = c.card_hash AND e.model = ?
        WHERE e.book_id IS NULL""", [EMBED_MODEL]).fetchall()
    print(f"[embed] 새로 계산할 카드 {len(todo)}개 (나머지는 카드가 안 바뀌어 재사용)")
    calls = 0
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        vecs = embed([t for _, _, t in chunk], "RETRIEVAL_DOCUMENT")
        calls += 1
        con.executemany("INSERT INTO book_embeddings VALUES (?, ?, ?, ?, ?)",
                        [[bid, h, EMBED_MODEL, v, now_utc()] for (bid, h, _), v in zip(chunk, vecs)])
        print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
    print(f"[embed] 임베딩 API 호출 {calls}번")
    con.close()


if __name__ == "__main__":
    run()
