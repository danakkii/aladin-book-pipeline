"""원본(raw_responses, 정보나루) → 정제(clean) 계층. 매번 원본에서 다시 만든다.

- stg_d4l_new      마포중앙도서관 신규 등록. ISBN별 가장 이른 reg_date = 입고일
- stg_d4l_popular  인기 대출 500권 (기존 카탈로그)
- stg_d4l_detail   usageAnalysisList: 책 소개, KDC, 키워드, 함께 대출, 추천. ISBN별 최신 응답 +
                   키워드가 처음 관측된 시각 (신간 키워드 생성 지연 측정용)
- clean_books      책 한 권 한 행. 신간(2026년 발행, 국내 ISBN) + 기존 카탈로그
- dq_report        묶음별 품질 지표

사용:
    python -m pipeline.build_clean
"""
from __future__ import annotations

from pipeline.common import connect

SQL = """
CREATE OR REPLACE TABLE stg_d4l_new AS
WITH d AS (
  SELECT fetched_at, unnest(from_json(body->'response'->'docs', '["JSON"]'))->'doc' AS x
  FROM raw_responses WHERE source = 'd4l_new'
)
SELECT
  x->>'isbn13'                                 AS isbn13,
  trim(x->>'bookname')                         AS title,
  trim(x->>'authors')                          AS authors,
  trim(x->>'publisher')                        AS publisher,
  try_cast(x->>'publication_year' AS INT)      AS publication_year,
  nullif(trim(x->>'class_no'), '')             AS class_no,
  try_cast(x->>'reg_date' AS DATE)             AS reg_date,      -- 도서관 등록일 = 입고일
  min(fetched_at) OVER (PARTITION BY x->>'isbn13') AS first_seen_at  -- 우리가 처음 본 시각
FROM d
WHERE coalesce(x->>'isbn13', '') <> ''
-- 같은 책이 복본으로 여러 번 등록되면 첫 등록만
QUALIFY row_number() OVER (PARTITION BY isbn13 ORDER BY reg_date, fetched_at) = 1;

CREATE OR REPLACE TABLE stg_d4l_popular AS
WITH d AS (
  SELECT raw_id, unnest(from_json(body->'response'->'docs', '["JSON"]'))->'doc' AS x
  FROM raw_responses WHERE source = 'd4l_popular'
)
SELECT
  x->>'isbn13' AS isbn13, try_cast(x->>'ranking' AS INT) AS ranking,
  try_cast(x->>'loan_count' AS INT) AS loan_count,
  trim(x->>'bookname') AS title, trim(x->>'authors') AS authors, trim(x->>'publisher') AS publisher,
  try_cast(x->>'publication_year' AS INT) AS publication_year, nullif(trim(x->>'class_no'), '') AS class_no
FROM d
QUALIFY row_number() OVER (PARTITION BY isbn13 ORDER BY raw_id DESC) = 1;

CREATE OR REPLACE TABLE stg_d4l_detail AS
WITH r AS (
  SELECT raw_id, fetched_at, request->>'isbn13' AS isbn13, body->'response' AS resp
  FROM raw_responses WHERE source = 'd4l_detail'
),
kw_seen AS (
  SELECT isbn13, count(*) AS fetches,
         min(fetched_at) AS first_fetched_at,
         min(fetched_at) FILTER (json_array_length(resp->'keywords') > 0) AS keywords_first_seen_at
  FROM r GROUP BY 1
)
SELECT
  r.isbn13,
  nullif(trim(resp->'book'->>'description'), '')  AS description,
  nullif(trim(resp->'book'->>'class_no'), '')     AS class_no,
  nullif(trim(resp->'book'->>'class_nm'), '')     AS class_nm,
  try_cast(resp->'book'->>'loanCnt' AS INT)       AS total_loans,
  list_transform(from_json(coalesce(resp->'keywords', '[]'), '["JSON"]'),
      lambda k: {'word': k->'keyword'->>'word', 'weight': try_cast(k->'keyword'->>'weight' AS DOUBLE)}) AS keywords,
  list_transform(from_json(coalesce(resp->'coLoanBooks', '[]'), '["JSON"]'), lambda b: b->'book'->>'isbn13')    AS co_loan_isbns,
  list_transform(from_json(coalesce(resp->'maniaRecBooks', '[]'), '["JSON"]'), lambda b: b->'book'->>'isbn13')  AS mania_isbns,
  list_transform(from_json(coalesce(resp->'readerRecBooks', '[]'), '["JSON"]'), lambda b: b->'book'->>'isbn13') AS reader_isbns,
  k.fetches, k.first_fetched_at, k.keywords_first_seen_at
FROM r JOIN kw_seen k USING (isbn13)
QUALIFY row_number() OVER (PARTITION BY r.isbn13 ORDER BY raw_id DESC) = 1;

CREATE OR REPLACE TABLE clean_books AS
WITH base AS (
  SELECT isbn13, 'new' AS book_source, title, authors, publisher, publication_year, class_no AS list_class_no,
         reg_date, first_seen_at, NULL::INT AS popular_rank
  FROM stg_d4l_new
  WHERE publication_year >= 2026 AND regexp_matches(isbn13, '^(97889|97911)')
  UNION ALL
  SELECT isbn13, 'popular', title, authors, publisher, publication_year, class_no,
         NULL::DATE, NULL::TIMESTAMPTZ, ranking
  FROM stg_d4l_popular
)
SELECT
  b.isbn13 AS book_id, b.book_source, b.title, b.authors, b.publisher, b.publication_year,
  coalesce(d.class_no, b.list_class_no)   AS kdc,
  left(coalesce(d.class_no, b.list_class_no), 1) AS kdc_class,
  d.class_nm                              AS kdc_name,
  b.reg_date, b.first_seen_at, b.popular_rank, d.total_loans,
  d.description,
  len(d.keywords)                          AS n_keywords,
  d.keywords, d.co_loan_isbns, d.mania_isbns, d.reader_isbns,
  d.keywords_first_seen_at,
  d.isbn13 IS NOT NULL                     AS has_detail,
  CASE WHEN length(coalesce(d.description, '')) >= 50 THEN 'L2' ELSE 'L1' END AS input_level
FROM base b LEFT JOIN stg_d4l_detail d USING (isbn13)
-- 신간이면서 인기 도서인 경우(드묾)는 신간으로 남긴다
QUALIFY row_number() OVER (PARTITION BY b.isbn13 ORDER BY b.book_source = 'new' DESC) = 1;

CREATE OR REPLACE TABLE dq_report AS
SELECT
  book_source,
  count(*)                                                   AS books,
  count(*) FILTER (has_detail)                               AS with_detail,
  count(*) FILTER (input_level = 'L2')                       AS with_description,
  round(median(length(description)))                         AS desc_median_len,
  count(*) FILTER (kdc IS NOT NULL)                          AS with_kdc,
  count(*) FILTER (n_keywords > 0)                           AS with_keywords,
  count(*) FILTER (len(co_loan_isbns) > 0)                   AS with_co_loan,
  min(reg_date) AS reg_from, max(reg_date) AS reg_to
FROM clean_books GROUP BY 1 ORDER BY 1;
"""


def run() -> None:
    con = connect()
    con.execute(SQL)
    print(con.sql("SELECT * FROM dq_report"))
    con.close()


if __name__ == "__main__":
    run()
