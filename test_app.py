import sys; sys.path.insert(0, "backend")
import ml

SAMPLE = dict(N=85,P=45,K=40,ph=6.4,temperature=25,humidity=83,rainfall=225,soil_type="Alluvial")
b = ml.load()
top = ml.predict(b, SAMPLE)
assert len(top) == 3 and top[0]["crop"] == "rice", top
assert 0 <= ml.soil_health(SAMPLE)["score"] <= 100
assert ml.fertilizer({**SAMPLE, "N": 0}, "rice")[0].startswith("N is")
try:
    from fastapi.testclient import TestClient
    from main import app
except ImportError:
    print("ML tests passed; API tests SKIPPED (fastapi not installed)")
else:
    c = TestClient(app)
    body = {**SAMPLE, "state": "West Bengal", "district": "Bardhaman"}
    r = c.post("/api/recommend", json=body); assert r.status_code == 200
    assert c.get(f"/api/report/{r.json()['id']}").content.startswith(b"%PDF")
    assert c.post("/api/recommend", json={**body, "ph": 20}).status_code == 422
    assert c.get("/api/meta").status_code == 200 and c.get("/").status_code == 200
    print("All tests passed")
