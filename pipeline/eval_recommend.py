"""추천 평가. 두 갈래:

A. 행동 기반 (사람 라벨 없음): coloan
   책 하나를 질의로 삼아 임베딩 이웃 5권을 뽑고, 정보나루 '함께 대출된 도서'와 겹치는지 본다.
   함께 대출 목록 중 우리 카탈로그에 있는 책이 1권 이상인 책만 평가.
   비교 기준선: 같은 KDC 대분류에서 무작위 5권, 전체에서 무작위 5권.
   ※ 함께 대출은 '같이 빌린' 행동이라 내용 유사와 같지 않다. 높을 필요는 없고 기준선보다 나은지가 핵심.

B. 자연어 질문 (사람 라벨): pool → (사람이 라벨링) → score
   pool : eval/queries.txt 30개를 두 방식으로 추천 (sim = 임베딩만, full = 분위기·분야 보너스 포함)
          두 방식 상위 5권의 합집합을 eval/labels.csv 로 (pooling). label 칸은 비워 둔다
   score: label(1 = 요청에 맞음, 0 = 아님)을 채운 뒤 방식별 Precision@5, MRR, Recall@5(풀 기준) 계산
   ※ 라벨은 사람이 한다. LLM이 채점하면 LLM이 만든 태그를 LLM이 채점하는 순환이 된다.

사용:
    python -m pipeline.eval_recommend coloan
    python -m pipeline.eval_recommend pool
    python -m pipeline.eval_recommend score
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from pipeline.common import ROOT, connect
from pipeline.embed_cards import EMBED_MODEL
from pipeline.recommend import P_HOLD, W_KDC, W_MOOD, parse_query, recommend

QUERIES = ROOT / "eval" / "queries.txt"
LABELS = ROOT / "eval" / "labels.csv"
VARIANTS = {"sim": (0.0, 0.0, 0.0), "full": (W_MOOD, W_KDC, P_HOLD)}


def coloan() -> None:
    con = connect(read_only=True)
    print(con.sql(f"""
    WITH cards AS (
      SELECT c.book_id, c.kdc_class, e.vec, b.co_loan_isbns
      FROM book_cards c
      JOIN book_embeddings e ON e.book_id = c.book_id AND e.card_hash = c.card_hash AND e.model = '{EMBED_MODEL}'
      JOIN clean_books b ON b.book_id = c.book_id
    ),
    pairs AS (SELECT book_id, unnest(co_loan_isbns) AS isbn FROM cards),
    q2 AS (  -- 함께 대출 중 우리 카탈로그에 있는 책이 1권 이상인 책만 질의로
      SELECT c.book_id, any_value(c.kdc_class) AS kdc_class, any_value(c.vec) AS vec, list(p.isbn) AS truth
      FROM cards c JOIN pairs p ON p.book_id = c.book_id JOIN cards t ON t.book_id = p.isbn
      GROUP BY c.book_id
    ),
    nn AS (
      SELECT q2.book_id, c.book_id AS nb,
             row_number() OVER (PARTITION BY q2.book_id ORDER BY array_cosine_similarity(q2.vec, c.vec) DESC) AS r
      FROM q2 JOIN cards c ON c.book_id <> q2.book_id
    ),
    rnd_kdc AS (
      SELECT q2.book_id, c.book_id AS nb,
             row_number() OVER (PARTITION BY q2.book_id ORDER BY hash(q2.book_id || c.book_id)) AS r
      FROM q2 JOIN cards c ON c.book_id <> q2.book_id AND c.kdc_class = q2.kdc_class
    ),
    rnd AS (
      SELECT q2.book_id, c.book_id AS nb,
             row_number() OVER (PARTITION BY q2.book_id ORDER BY hash(c.book_id || q2.book_id)) AS r
      FROM q2 JOIN cards c ON c.book_id <> q2.book_id
    ),
    hits AS (
      SELECT '임베딩 이웃' AS method, book_id, nb FROM nn WHERE r <= 5
      UNION ALL SELECT '같은 KDC 무작위', book_id, nb FROM rnd_kdc WHERE r <= 5
      UNION ALL SELECT '전체 무작위', book_id, nb FROM rnd WHERE r <= 5
    )
    SELECT method, count(DISTINCT h.book_id) AS query_books,
           round(avg(hit)::DOUBLE, 3) AS hit_rate_at5,          -- 5권 중 1권 이상 함께 대출
           round(avg(n_hit) / 5, 3)  AS precision_at5
    FROM (
      SELECT h.method, h.book_id, max((list_contains(q2.truth, h.nb))::INT) AS hit,
             sum((list_contains(q2.truth, h.nb))::INT) AS n_hit
      FROM hits h JOIN q2 USING (book_id) GROUP BY 1, 2
    ) h GROUP BY 1 ORDER BY 1"""))
    con.close()


def read_queries() -> list[str]:
    return [l.strip() for l in QUERIES.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def pool() -> None:
    if LABELS.exists():
        raise SystemExit(f"{LABELS} 가 이미 있습니다. 라벨을 덮어쓰지 않도록 중단합니다.")
    rows = []
    for i, q in enumerate(read_queries(), 1):
        parsed = parse_query(q)               # 같은 해석으로 두 방식을 비교 (해석 차이를 빼기 위해)
        ranked = {name: recommend(q, 5, parsed, w)["results"] for name, w in VARIANTS.items()}
        seen = {}
        for name, res in ranked.items():
            for rank, r in enumerate(res, 1):
                d = seen.setdefault(r["book_id"], {"query": q, "book_id": r["book_id"], "title": r["title"],
                                                   "moods": "/".join(r["moods"]), "summary": r["summary"],
                                                   "tag_status": r["tag_status"], "rank_sim": "", "rank_full": ""})
                d[f"rank_{name}"] = rank
        rows += list(seen.values())
        print(f"  {i}. {q} → 해석 {parsed['moods']} {parsed['kdc_classes']}, 후보 {len(seen)}권", flush=True)
        time.sleep(4)   # 분당 15회 한도 안쪽으로
    LABELS.parent.mkdir(exist_ok=True)
    with LABELS.open("w", encoding="utf-8-sig", newline="") as f:   # 엑셀에서 바로 열리게 BOM
        w = csv.DictWriter(f, fieldnames=["query", "label", "book_id", "title", "moods", "summary",
                                          "tag_status", "rank_sim", "rank_full"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "label": ""})
    print(f"\n라벨링 파일: {LABELS} ({len(rows)}행). label 칸에 1(맞음)/0(아님)을 채운 뒤 score 를 실행하세요.")


def score() -> None:
    rows = list(csv.DictReader(LABELS.open(encoding="utf-8-sig")))
    unlabeled = [r for r in rows if r["label"].strip() not in ("0", "1")]
    if unlabeled:
        raise SystemExit(f"라벨이 비어 있는 행 {len(unlabeled)}개. 모두 채운 뒤 실행하세요.")
    by_q = {}
    for r in rows:
        by_q.setdefault(r["query"], []).append(r)
    print(f"질문 {len(by_q)}개, 라벨 {len(rows)}개\n")
    for name in VARIANTS:
        p5 = mrr = rec = 0.0
        for q, rs in by_q.items():
            relevant = {r["book_id"] for r in rs if r["label"] == "1"}
            ranked = sorted((r for r in rs if r[f"rank_{name}"]), key=lambda r: int(r[f"rank_{name}"]))
            hits = [r["book_id"] in relevant for r in ranked[:5]]
            p5 += sum(hits) / 5
            mrr += next((1 / (i + 1) for i, h in enumerate(hits) if h), 0)
            rec += sum(hits) / len(relevant) if relevant else 0
        n = len(by_q)
        print(f"{name:5s}  Precision@5 {p5 / n:.3f}  MRR {mrr / n:.3f}  Recall@5(풀 기준) {rec / n:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["coloan", "pool", "score"])
    {"coloan": coloan, "pool": pool, "score": score}[ap.parse_args().what]()


if __name__ == "__main__":
    main()
