from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import shap
from tensorflow.keras.models import load_model

# ------------------------
# Load artifacts
# ------------------------
model = load_model("lstm_workload_model.h5", compile=False)
scaler = joblib.load("scaler.save")

FEATURES = [
    "req_cpu",
    "assigned_mem",
    "priority",
    "scheduling_class",
    "avg_cpu",
    "cycles_per_instruction"
]

WINDOW_SIZE = 10
COST_PER_CPU = 5000

# Dummy background data for SHAP (VERY IMPORTANT)
background = np.zeros((50, len(FEATURES)))

def lstm_predict(x):
    x = np.repeat(x.reshape(-1,1,len(FEATURES)), WINDOW_SIZE, axis=1)
    return model.predict(x)

explainer = shap.KernelExplainer(lstm_predict, background)

# ------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class CloudInput(BaseModel):
    req_cpu: float
    assigned_mem: float
    priority: int
    scheduling_class: int
    avg_cpu: float
    cycles_per_instruction: float

@app.post("/predict")
def predict(data: CloudInput):

    input_df = pd.DataFrame([[getattr(data,f) for f in FEATURES]], columns=FEATURES)
    scaled = scaler.transform(input_df)

    lstm_input = np.repeat(scaled.reshape(1,1,-1), WINDOW_SIZE, axis=1)

    pred = float(model.predict(lstm_input)[0][0])

    # Cost
    cost = pred * COST_PER_CPU

    # SLA
    if pred > 0.75 or data.avg_cpu > 0.8:
        sla = "HIGH"
    elif pred > 0.55:
        sla = "MEDIUM"
    else:
        sla = "LOW"

    # SHAP explanation
    shap_vals = explainer.shap_values(scaled)[0][0]

    explanation = dict(zip(FEATURES, shap_vals.tolist()))

    return {
        "predicted_cpu": round(pred*100,2),
        "predicted_cost": round(cost,2),
        "sla_risk": sla,
        "explanation": explanation
    }
