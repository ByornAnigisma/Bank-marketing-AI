"""FastAPI service: send customer details, get back a response probability."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.bank_marketing.monitor import log_prediction
from src.bank_marketing.predict import Predictor

# simple in-memory counters shown at /metrics
STATS = {"requests": 0, "errors": 0, "contact_decisions": 0, "total_latency_ms": 0.0}


class Customer(BaseModel):
    """Input fields. Ranges are checked automatically by pydantic."""

    age: int = Field(ge=17, le=100)
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int = Field(ge=1, le=100)
    pdays: int = Field(ge=0, le=999)
    previous: int = Field(ge=0, le=100)
    poutcome: str
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float
    nr_employed: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35,
                "job": "admin.",
                "marital": "married",
                "education": "university.degree",
                "default": "no",
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "month": "may",
                "day_of_week": "mon",
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "nonexistent",
                "emp_var_rate": 1.1,
                "cons_price_idx": 93.994,
                "cons_conf_idx": -36.4,
                "euribor3m": 4.857,
                "nr_employed": 5191.0,
            }
        }
    }


class Prediction(BaseModel):
    """Output fields."""

    probability: float
    decision: str
    threshold: float
    model_version: str


@asynccontextmanager
async def lifespan(app):
    """Load the model once when the server starts."""
    app.state.predictor = None
    try:
        app.state.predictor = Predictor()
    except FileNotFoundError as error:
        print(f"WARNING: {error}")
    yield


app = FastAPI(
    title="Bank Marketing Response API",
    description="Predicts the chance that a customer says yes to a term deposit offer.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home():
    """Send people who open the plain address to the interactive docs page."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """Used by Docker, Render and CI to check that the service is alive."""
    model_loaded = app.state.predictor is not None
    return {"status": "ok" if model_loaded else "model_not_loaded", "model_loaded": model_loaded}


@app.get("/model-info")
def model_info():
    """Show which model is running and how it scored on the test set."""
    if app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return app.state.predictor.metadata


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    """Return the probability and a contact / do_not_contact decision."""
    if app.state.predictor is None:
        STATS["errors"] += 1
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()
    record = customer.model_dump()
    result = app.state.predictor.predict_one(record)

    # update counters and write the prediction to the log for monitoring
    STATS["requests"] += 1
    STATS["contact_decisions"] += int(result["decision"] == "contact")
    STATS["total_latency_ms"] += (time.perf_counter() - start) * 1000
    log_prediction(record, result["probability"], result["decision"], result["model_version"])
    return result


@app.get("/metrics")
def metrics():
    """Basic operational numbers (request count, errors, latency)."""
    requests = STATS["requests"]
    return {
        "requests": requests,
        "errors": STATS["errors"],
        "contact_rate": round(STATS["contact_decisions"] / requests, 3) if requests else 0.0,
        "avg_latency_ms": round(STATS["total_latency_ms"] / requests, 2) if requests else 0.0,
    }
