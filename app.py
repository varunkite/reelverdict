import json, os, sqlite3
from contextlib import closing
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).parent
MODEL_DIR = os.getenv("MODEL_DIR", str(ROOT / "model"))
DB = ROOT / "reviews.db"
MOVIES = json.loads((ROOT / "movies.json").read_text())

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()


def db():
    return sqlite3.connect(DB)


with closing(db()) as con, con:
    con.execute("""CREATE TABLE IF NOT EXISTS reviews (
        id INTEGER PRIMARY KEY, movie_id TEXT, text TEXT,
        label TEXT, confidence REAL)""")


def predict(text: str):
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0]
    i = int(probs.argmax())
    return model.config.id2label[i], float(probs[i])


class Review(BaseModel):
    text: str = Field(min_length=3, max_length=5000)


def check(movie_id: str):
    if movie_id not in {m["id"] for m in MOVIES}:
        raise HTTPException(404, "Movie not found")


app = FastAPI(title="Reel Verdict")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/movies")
def movies():
    with closing(db()) as con:
        rows = con.execute("""SELECT movie_id, COUNT(*), SUM(label='POSITIVE')
                              FROM reviews GROUP BY movie_id""").fetchall()
    stats = {r[0]: (r[1], r[2]) for r in rows}
    out = []
    for m in MOVIES:
        total, pos = stats.get(m["id"], (0, 0))
        poster = ROOT / "static" / "posters" / f"{m['id']}.jpg"
        out.append({**m, "total": total,
                    "score": round(100 * pos / total) if total else None,
                    "poster": f"/static/posters/{poster.name}" if poster.exists() else None})
    return out


@app.get("/api/movies/{movie_id}/reviews")
def reviews(movie_id: str):
    check(movie_id)
    with closing(db()) as con:
        rows = con.execute("""SELECT text, label, confidence FROM reviews
                              WHERE movie_id=? ORDER BY id DESC LIMIT 20""",
                           (movie_id,)).fetchall()
    return [{"text": t, "label": l, "confidence": c} for t, l, c in rows]


@app.post("/api/movies/{movie_id}/reviews")
def add_review(movie_id: str, review: Review):
    check(movie_id)
    text = review.text.strip()
    if len(text) < 3:
        raise HTTPException(422, "Review is too short")
    label, confidence = predict(text)
    with closing(db()) as con, con:
        con.execute("INSERT INTO reviews (movie_id, text, label, confidence) VALUES (?,?,?,?)",
                    (movie_id, text, label, confidence))
    return {"label": label, "confidence": confidence}
