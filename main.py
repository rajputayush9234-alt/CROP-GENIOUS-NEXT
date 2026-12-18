import io, json, sqlite3
from pathlib import Path
from typing import Literal
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from xml.sax.saxutils import escape
import ml

ROOT = Path(__file__).parent
DB = ROOT / "history.db"
bundle = ml.load()
app = FastAPI(title="Smart Crop API")

def db(sql, args=()):
    con = sqlite3.connect(DB)
    try:
        with con:
            cur = con.execute(sql, args)
            return cur.lastrowid, cur.fetchall()
    finally:
        con.close()

db("CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, data TEXT)")

class Soil(BaseModel):
    N: float = Field(ge=0, le=200)
    P: float = Field(ge=0, le=200)
    K: float = Field(ge=0, le=250)
    ph: float = Field(ge=3, le=10)

class Inputs(Soil):
    temperature: float = Field(ge=0, le=55)
    humidity: float = Field(ge=0, le=100)
    rainfall: float = Field(ge=0, le=500)
    soil_type: Literal["Alluvial","Black","Red","Laterite","Sandy","Clay","Loamy"]
    state: str = Field(min_length=2, max_length=50)
    district: str = Field(min_length=2, max_length=50)

@app.post("/api/recommend")
def recommend(x: Inputs):
    d = x.model_dump()
    top = ml.predict(bundle, d)
    res = {"inputs": d, "top": top, "soil": ml.soil_health(d), "model": bundle["name"],
           "fertilizer": ml.fertilizer(d, top[0]["crop"])}
    res["id"], _ = db("INSERT INTO history(data) VALUES(?)", (json.dumps(res),))
    return res

@app.post("/api/soil")
def soil(x: Soil):
    return ml.soil_health(x.model_dump())

@app.get("/api/meta")
def meta():
    rows = [json.loads(r[0]) for r in db("SELECT data FROM history")[1]]
    counts = {}
    for r in rows:
        c = r["top"][0]["crop"]; counts[c] = counts.get(c, 0) + 1
    return {"crops": ml.CROPS, "soils": ml.SOILS, "model": bundle["name"], "scores": bundle["scores"],
            "source": bundle["source"], "importance": bundle["importance"], "total": len(rows), "counts": counts}

@app.get("/api/weather")
def weather(district: str, state: str):
    try:
        places = httpx.get("https://geocoding-api.open-meteo.com/v1/search", timeout=8,
                           params={"name": district, "countryCode": "IN", "count": 10}).raise_for_status().json().get("results", [])
        place = next((p for p in places if p.get("admin1", "").lower() == state.lower()), None)
        if not place:
            raise HTTPException(404, "District not found in that state. Enter the weather values by hand.")
        w = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
            "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
            "current": "temperature_2m,relative_humidity_2m", "daily": "precipitation_sum"}).raise_for_status().json()
    except httpx.HTTPError:
        raise HTTPException(502, "Weather service unavailable. Enter the values by hand.")
    return {"temperature": w["current"]["temperature_2m"], "humidity": w["current"]["relative_humidity_2m"],
            "rain_7day": round(sum(v or 0 for v in w["daily"]["precipitation_sum"]), 1)}

@app.get("/api/report/{rid}")
def report(rid: int):
    rows = db("SELECT data FROM history WHERE id=?", (rid,))[1]
    if not rows: raise HTTPException(404, "Report not found")
    r = json.loads(rows[0][0]); s = getSampleStyleSheet(); buf = io.BytesIO()
    P = lambda t, st="BodyText": Paragraph(escape(t), s[st])
    story = [P("Crop Recommendation Report", "Title"), P("Inputs", "Heading2")]
    story += [P(f"{k}: {v}") for k, v in r["inputs"].items()]
    story += [P("Top crops", "Heading2")] + [P(f"{c['crop'].title()}: suitability {c['suitability']}, model confidence {c['confidence']}%") for c in r["top"]]
    story += [P(f"Soil health score: {r['soil']['score']}/100"), P("Fertilizer guidance", "Heading2")] + [P(t) for t in r["fertilizer"]]
    story += [P(f"Model: {r['model']}. Advisory only: confirm with a soil test and your local Krishi Vigyan Kendra.")]
    SimpleDocTemplate(buf).build(story)
    return Response(buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=crop-report-{rid}.pdf"})

@app.get("/")
def home():
    return FileResponse(ROOT.parent / "frontend" / "index.html")
