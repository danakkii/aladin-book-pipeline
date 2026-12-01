"""추천 API. DuckDB 는 읽기 전용 (적재 스크립트와 동시에 띄우지 말 것).

실행:
    .venv\\Scripts\\python -m uvicorn api:app --port 8000
호출:
    http://localhost:8000/recommend?q=요즘 지쳐서 위로가 되는 에세이
"""
from fastapi import FastAPI, Query

from pipeline.recommend import recommend

app = FastAPI(title="신간 AI 추천 후보 데모")


@app.get("/recommend")
def get_recommend(q: str = Query(..., min_length=2), k: int = Query(5, ge=1, le=20)):
    return recommend(q, k)
