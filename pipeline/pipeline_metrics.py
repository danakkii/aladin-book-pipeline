"""파이프라인 지표: 신간 노출 시간, 갱신 비용.

1. 신간 노출 시간 (신간, 책별)
   reg_date (도서관 등록)
     → first_seen_at   (우리가 정보나루에서 처음 본 시각 = 정보나루 반영 + 수집 주기)
     → first_tag_at    (첫 태그 생성 = 추천 후보 진입, 보류 포함)
   중앙값, 90분위를 일 단위로. 이번 데모는 한 달치를 한 번에 받았으므로 '반영 지연'은 실측 하한이 아니라
   백필(backfill) 값이 섞여 있다는 점을 같이 출력한다. 매일 증분으로 돌려야 진짜 지연이 나온다.

2. 키워드 생성 지연 (신간)
   상세를 처음 받았을 때 키워드가 있었던 비율. --refresh-new 로 다시 받은 뒤 처음 관측된 시각.

3. 갱신 비용 (LLM 호출 수)
   카드 해시로 건너뛴 덕분에, 전체 재처리 대비 실제 호출이 얼마였나.
   - 전체 재처리 = (책 × 입력 수준 × 회차) 전부 다시 호출
   - 변경분만 = 카드 해시가 바뀐(또는 새) 것만
   tag_runs 의 (book_id, input_level, run_no) 조합 수와, 그 조합이 여러 실행에 걸쳐 쌓였는지를 본다.

사용:
    python -m pipeline.pipeline_metrics
"""
from __future__ import annotations

from pipeline.common import connect


def main() -> None:
    con = connect(read_only=True)

    print("1) 신간 노출 시간 (일)")
    print(con.sql("""
      WITH t AS (SELECT book_id, min(requested_at) AS first_tag_at FROM tag_runs GROUP BY 1)
      SELECT count(*) AS books,
             median(date_diff('day', b.reg_date, b.first_seen_at::DATE))          AS 등록_to_수집_중앙값,
             quantile_cont(date_diff('day', b.reg_date, b.first_seen_at::DATE), 0.9) AS 등록_to_수집_p90,
             median(date_diff('minute', b.first_seen_at, t.first_tag_at)) / 60.0   AS 수집_to_태그_중앙값_시간,
             median(date_diff('day', b.reg_date, t.first_tag_at::DATE))           AS 등록_to_후보진입_중앙값
      FROM clean_books b JOIN t USING (book_id)
      WHERE b.book_source = 'new'"""))
    print("   ※ 첫 수집이 한 달치 백필이라 '등록→수집'에는 백필 대기 시간이 섞여 있음.")
    print("     정보나루 자체 반영 지연은 실행 시점의 최신 reg_date 와 실행일 차이로 본다:")
    print(con.sql("""
      SELECT run_id, started_at::DATE AS 실행일, watermark AS 최신_reg_date,
             date_diff('day', watermark::DATE, started_at::DATE) AS 반영_지연_일
      FROM ingest_runs WHERE source = 'd4l_new' AND status = 'ok' ORDER BY started_at"""))

    print("2) 신간 키워드 생성")
    print(con.sql("""
      SELECT count(*) AS 신간, count(*) FILTER (n_keywords > 0) AS 키워드있음,
             round(100.0 * count(*) FILTER (n_keywords > 0) / count(*), 1) AS 비율,
             -- 상세를 처음 받았을 땐 없다가 재조회에서 생긴 책 (상세 첫 수집 시각과 비교해야 함)
             count(*) FILTER (d.keywords_first_seen_at > d.first_fetched_at) AS 재조회로_새로_생긴_책
      FROM clean_books b JOIN stg_d4l_detail d ON d.isbn13 = b.book_id
      WHERE b.book_source = 'new' AND b.has_detail"""))

    print("3) 갱신 비용 (LLM 호출)")
    print(con.sql("""
      WITH runs AS (SELECT DISTINCT book_id, input_level, run_no, card_hash FROM tag_runs)
      SELECT (SELECT count(*) FROM tag_runs)                          AS 실제_호출,
             (SELECT count(*) FROM runs)                              AS 고유_작업,
             (SELECT count(DISTINCT book_id) FROM tag_runs)           AS 책,
             (SELECT count(*) FROM tag_runs WHERE 'api_error' = ANY(errors)) AS API_실패"""))
    print("   ※ 실행이 여러 번 끊겼다 재개됐지만 '실제 호출 = 고유 작업'이면 중복 호출이 0이라는 뜻.")
    print("     새 신간 N권이 들어오면 추가 비용은 N × (L1 + L2) 호출이고, 기존 책은 카드가 안 바뀌면 0.")
    con.close()


if __name__ == "__main__":
    main()
