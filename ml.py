"""Crop data, training, prediction and soil logic."""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).parent
FEATURES = ["N","P","K","temperature","humidity","ph","rainfall"]
SPREAD = np.array([12, 9, 8, 2.5, 6, .4, 25])
SOILS = ["Alluvial","Black","Red","Laterite","Sandy","Clay","Loamy"]
# name: (N,P,K,temp,humidity,ph,rain), soils, season
_C = """rice|80,48,40,24,82,6.4,230|Alluvial,Clay,Loamy|Kharif
maize|78,48,20,23,65,6.2,85|Alluvial,Loamy,Red,Black|Kharif/Rabi
chickpea|40,68,80,19,17,7.3,80|Black,Loamy,Alluvial|Rabi
kidneybeans|21,68,20,20,22,5.8,106|Loamy,Red|Rabi
pigeonpeas|21,68,20,28,48,5.8,150|Red,Black,Loamy|Kharif
mothbeans|21,48,20,28,53,6.8,51|Sandy,Loamy|Kharif
mungbean|21,48,20,29,85,6.7,48|Loamy,Sandy,Alluvial|Kharif/Zaid
blackgram|40,68,19,30,65,7.1,68|Black,Loamy,Clay|Kharif
lentil|19,68,19,25,65,6.9,46|Alluvial,Loamy,Clay|Rabi
pomegranate|19,19,40,22,90,6.4,108|Red,Sandy,Loamy,Black|Perennial
banana|100,82,50,27,80,6.0,105|Alluvial,Loamy,Clay|Perennial
mango|20,27,30,31,50,5.8,95|Alluvial,Laterite,Red,Loamy|Perennial
grapes|23,132,200,24,82,6.0,70|Black,Red,Sandy,Loamy|Perennial
watermelon|99,17,50,26,85,6.5,50|Sandy,Loamy|Zaid
muskmelon|100,18,50,29,92,6.4,25|Sandy,Loamy,Alluvial|Zaid
apple|21,134,200,23,92,5.9,113|Loamy|Perennial (hills)
orange|20,17,10,23,92,7.0,110|Loamy,Red,Alluvial|Perennial
papaya|50,59,50,34,92,6.7,143|Alluvial,Loamy,Red|Perennial
coconut|22,17,31,27,95,6.0,176|Laterite,Sandy,Alluvial,Red|Perennial
cotton|118,46,20,24,80,6.9,80|Black,Alluvial|Kharif
jute|78,47,40,25,80,6.7,175|Alluvial,Clay,Loamy|Kharif
coffee|101,29,30,26,58,6.8,158|Laterite,Red,Loamy|Perennial"""
CROPS = {n: {"ideal": dict(zip(FEATURES, map(float, v.split(",")))), "soils": s.split(","), "season": w}
         for n, v, s, w in (line.split("|") for line in _C.splitlines())}

def dataset():
    real = HERE / "Crop_recommendation.csv"
    if real.exists():
        return pd.read_csv(real).rename(columns={"label": "crop"}), "Crop_recommendation.csv"
    rng = np.random.default_rng(42)
    frames = []
    for name, c in CROPS.items():
        x = rng.normal(list(c["ideal"].values()), SPREAD, (100, 7)).clip(0)
        frames.append(pd.DataFrame(x, columns=FEATURES).assign(crop=name))
    return pd.concat(frames), "synthetic (generated from typical crop ranges)"

def train():
    df, source = dataset()
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df.crop, test_size=.2, stratify=df.crop, random_state=42)
    models = {"Random Forest": RandomForestClassifier(150, min_samples_leaf=2, random_state=42),
              "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42)}
    scores = {}
    for name, m in models.items():
        cv = cross_val_score(m, Xtr, ytr, cv=5, scoring="f1_macro").mean()
        p = m.fit(Xtr, ytr).predict(Xte)
        scores[name] = {"cv_f1": cv, "test_accuracy": accuracy_score(yte, p), "test_f1": f1_score(yte, p, average="macro")}
    best = max(scores, key=lambda n: scores[n]["cv_f1"])  # chosen on CV, not the test set
    bundle = {"model": models[best], "name": best, "scores": scores, "source": source,
              "importance": dict(zip(FEATURES, models[best].feature_importances_.tolist()))}
    joblib.dump(bundle, HERE / "model.joblib")
    return bundle

def load():
    f = HERE / "model.joblib"
    return joblib.load(f) if f.exists() else train()

def predict(bundle, d):
    m = bundle["model"]
    probs = m.predict_proba(pd.DataFrame([{f: d[f] for f in FEATURES}]))[0]
    out = []
    for name, p in zip(m.classes_, probs):
        c = CROPS.get(name)
        if not c: continue
        soil_ok = d["soil_type"] in c["soils"]
        fit = []
        for i, f in enumerate(FEATURES):
            gap = (d[f] - c["ideal"][f]) / SPREAD[i]
            fit.append({"factor": f, "value": d[f], "typical": c["ideal"][f],
                        "status": "good" if abs(gap) <= 1.5 else "high" if gap > 0 else "low",
                        "importance": bundle["importance"][f]})
        out.append({"crop": name, "confidence": round(float(p) * 100, 1),
                    "suitability": round(float(p) * (100 if soil_ok else 75), 1),
                    "soil_match": soil_ok, "season": c["season"],
                    "factors": sorted(fit, key=lambda x: -x["importance"])})
    return sorted(out, key=lambda x: -x["suitability"])[:3]

def soil_health(d):
    rows, score = [], 0
    for key, lo, hi in (("N",40,80), ("P",30,60), ("K",30,60), ("ph",6.0,7.5)):
        level = "Low" if d[key] < lo else "High" if d[key] > hi else "Medium"
        score += 25 if level == "Medium" else 15 if level == "High" else 8
        rows.append({"nutrient": key, "value": d[key], "level": level})
    return {"score": score, "rows": rows}

def fertilizer(d, crop):
    ideal, tips = CROPS[crop]["ideal"], []
    for key, product in (("N","Urea (46% N), in split doses"), ("P","DAP or Single Super Phosphate"), ("K","Muriate of Potash")):
        gap = ideal[key] - d[key]
        if gap > 10: tips.append(f"{key} is about {gap:.0f} units below typical for {crop}: consider {product}.")
    if d["ph"] < 5.5: tips.append("Soil is acidic: ask about agricultural lime.")
    if d["ph"] > 8: tips.append("Soil is alkaline: ask about gypsum and organic matter.")
    return tips or ["No major N, P, K gap for this crop. Maintain with compost or farmyard manure."]

if __name__ == "__main__":
    b = train()
    print(b["source"], "| selected:", b["name"])
    for n, s in b["scores"].items(): print(n, {k: round(v, 4) for k, v in s.items()})
