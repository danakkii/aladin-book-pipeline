"""태그 검증 리포트 (tag_runs + clean_books).

1. 형식 검사 통과율
2. 일관성: 같은 카드를 3회 태깅했을 때 대표 분위기(첫 번째 mood)가
   3회 모두 같음 / 3회 중 2회 같음 / 모두 다름
   + 주제 태그 회차 간 평균 Jaccard
3. 정답 대조
   - KDC 대분류: LLM 추정 vs 실제 class_no 첫 자리 (회차별 정확도, 다수결 정확도)
   - 주제 태그 vs 정보나루 키워드 상위 20개: 태그 중 키워드와 겹치는 비율
4. 입력 수준 비교: 같은 책 L1 다수결 분위기 == L2 다수결 분위기 비율
5. 비용: 평균 입력, 출력 토큰, 지연

사용:
    python -m pipeline.eval_tags
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

import pandas as pd

from pipeline.common import connect


def load() -> pd.DataFrame:
    con = connect(read_only=True)
    df = con.execute("""
        SELECT t.book_id, t.input_level, t.run_no, t.valid, t.parsed, t.input_tokens, t.output_tokens, t.latency_s,
               b.kdc_class, b.book_source, list_transform(b.keywords[1:20], lambda k: k.word) AS kw
        FROM tag_runs t JOIN clean_books b USING (book_id)
    """).df()
    con.close()
    df["p"] = df["parsed"].apply(lambda s: json.loads(s) if isinstance(s, str) else None)
    return df


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def topic_hits(topics: list[str], kws) -> float:
    """주제 태그 중 정보나루 키워드와 겹치는 비율. 형태가 달라 부분 문자열 포함으로 느슨하게 본다."""
    if not topics or kws is None or kws is pd.NA or not hasattr(kws, "__len__") or len(kws) == 0:
        return float("nan")
    kws = [k for k in kws if k]
    hit = sum(1 for t in topics if any(k in t or t in k for k in kws if len(k) >= 2))
    return hit / len(topics)


def per_group(g: pd.DataFrame) -> pd.Series:
    ok = g[g["valid"]]
    moods = [p["moods"][0] for p in ok["p"]]
    top = Counter(moods).most_common(1)
    top_mood, top_n = (top[0] if top else (None, 0))
    topics = [set(p["topics"]) for p in ok["p"]]
    kdc = [p["kdc_class_guess"] for p in ok["p"]]
    kdc_major = Counter(kdc).most_common(1)[0][0] if kdc else None
    actual = g["kdc_class"].iloc[0]
    return pd.Series({
        "runs": len(g),
        "valid_runs": len(ok),
        "mood_major": top_mood,
        "mood_agree": "3/3" if top_n == 3 else ("2/3" if top_n == 2 else "다름"),
        "topic_jaccard": sum(jaccard(a, b) for a, b in combinations(topics, 2)) / max(1, len(list(combinations(topics, 2)))),
        "kdc_run_acc": sum(k == actual for k in kdc) / len(kdc) if kdc else float("nan"),
        "kdc_major_ok": kdc_major == actual,
        "topic_kw_hit": pd.Series([topic_hits(p["topics"], g["kw"].iloc[0]) for p in ok["p"]]).mean(),
    })


def main():
    df = load()
    if df.empty:
        print("tag_runs 가 비어 있음")
        return
    print(f"호출 {len(df)}건, 책 {df.book_id.nunique()}권")
    print(df.groupby(["book_source", "input_level"]).agg(calls=("book_id", "size"), books=("book_id", "nunique")).to_string(), "\n")

    print("1) 형식 검사 통과율")
    print(df.groupby(["book_source", "input_level"])["valid"].mean().round(3).to_string(), "\n")

    keys = ["book_source", "book_id", "input_level"]
    grp = df.groupby(keys).apply(per_group, include_groups=False).reset_index()
    by = ["book_source", "input_level"]

    # 정답 대조는 1회차 기준 (모든 책이 1회차는 있음). 신간 = 모델이 모르는 책, 인기 = 모델이 아는 책
    first = df[(df["run_no"] == 1) & df["valid"]].copy()
    first["kdc_ok"] = first.apply(lambda r: r["p"]["kdc_class_guess"] == r["kdc_class"], axis=1)
    first["kw_hit"] = first.apply(lambda r: topic_hits(r["p"]["topics"], r["kw"]), axis=1)
    print("2) 정답 대조 (1회차)")
    print(first.groupby(by).agg(books=("book_id", "size"), kdc_acc=("kdc_ok", "mean"),
                                topic_kw_hit=("kw_hit", "mean")).round(3).to_string())
    print("   ※ topic_kw_hit 는 정보나루 키워드가 있는 책만 (신간은 절반만 있음)\n")

    l1 = first[first["input_level"] == "L1"].set_index("book_id")
    l2 = first[first["input_level"] == "L2"].set_index("book_id")
    both = l1.join(l2, lsuffix="_l1", rsuffix="_l2", how="inner")
    if len(both):
        both["mood_same"] = both.apply(lambda r: r["p_l1"]["moods"][0] == r["p_l2"]["moods"][0], axis=1)
        print("3) 같은 책 L1 vs L2 (1회차): 소개가 없으면 무엇을 잃나")
        print(both.groupby("book_source_l1").agg(
            books=("mood_same", "size"), mood_same=("mood_same", "mean"),
            kdc_acc_l1=("kdc_ok_l1", "mean"), kdc_acc_l2=("kdc_ok_l2", "mean"),
            kw_hit_l1=("kw_hit_l1", "mean"), kw_hit_l2=("kw_hit_l2", "mean")).round(3).to_string(), "\n")

    multi = grp[grp["runs"] >= 3]
    if len(multi):
        print("4) 일관성 (3회 이상 태깅한 책): 대표 분위기 일치")
        print(pd.crosstab([multi["book_source"], multi["input_level"]], multi["mood_agree"]).to_string())
        print("   주제 태그 회차 간 Jaccard:", multi.groupby(by)["topic_jaccard"].mean().round(3).to_dict())
        # 확정 기준별: 기준을 통과한 책의 비율(커버리지)과 그 책들의 KDC 다수결 정확도
        rule = multi.assign(
            r1=True, r2=multi["mood_agree"].isin(["2/3", "3/3"]), r3=multi["mood_agree"] == "3/3")
        rows = []
        for name, col in [("1회 그대로", "r1"), ("3회 중 2회", "r2"), ("3회 모두", "r3")]:
            sel = rule[rule[col]]
            rows.append({"기준": name, "확정 비율": len(sel) / len(rule),
                         "확정된 책 KDC 정확도": sel["kdc_major_ok"].mean() if len(sel) else float("nan"),
                         "LLM 호출 배수": 1 if name == "1회 그대로" else 3})
        print("   확정 기준별:")
        print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")

    print("5) 비용 (호출당 평균)")
    print(df.groupby("input_level")[["input_tokens", "output_tokens", "latency_s"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
