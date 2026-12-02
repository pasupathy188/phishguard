"""
Serving API for the phishing classifier.

Fixes vs. the original draft:
  - /health actually reflects reality: it will NOT report "ok" if the model
    isn't loaded, or if Kafka streaming is enabled but the consumer thread
    has died.
  - Input is validated (empty, oversized, non-string) via Pydantic -> 422,
    never a raw traceback.
  - Structured logging instead of print().
  - Model and feature extraction failures become proper HTTP errors.
  - Kafka streaming is optional and config-gated (PHISHGUARD_KAFKA_ENABLED).
  - /metrics exposes in-process prediction counters for observability.
"""
import logging
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Security, Request
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config
from app.features import extract_features, is_known_safe_domain
from app.model_registry import get_current_model_file

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
log = logging.getLogger("phishguard.api")

app = FastAPI(title="PhishGuard", version="1.0.0")

# --- Rate limiting: per-client-IP, config-driven limit ---
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{config.RATE_LIMIT_PER_MINUTE}/minute"],
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# --- Observability: in-process counters, reset on restart ---
# A production deployment would export these to Prometheus. Here they are
# plain counters so /metrics works with no extra infrastructure.
_start_time = time.time()
_prediction_counts: Counter = Counter()

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def serve_ui():
    """Serves the web UI at the root path if it exists. The JSON endpoints
    are unaffected."""
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


# --- API key auth ---
# Disabled entirely if PHISHGUARD_API_KEYS is unset/empty (local dev default).
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str = Security(_api_key_header)) -> None:
    if not config.API_KEYS:
        return
    if api_key not in config.API_KEYS:
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


# --- Model state, tracked explicitly so /health can be honest about it ---
_model = None
_decision_threshold = 0.5
_model_load_error: Optional[str] = None
_kafka_consumer_alive = threading.Event()  # only meaningful if Kafka enabled
_ngram_vectorizer = None
_ngram_clf = None
_ensemble_lgbm_weight = 1.0


def load_model():
    global _model, _decision_threshold, _model_load_error
    global _ngram_vectorizer, _ngram_clf, _ensemble_lgbm_weight
    model_path = get_current_model_file(config.MODEL_DIR, config.MODEL_FILE)
    try:
        bundle = joblib.load(model_path)
        # Backward-compatible: older model files were a bare model, not a
        # {"model", "decision_threshold"} bundle.
        if isinstance(bundle, dict) and "model" in bundle:
            _model = bundle["model"]
            _decision_threshold = bundle.get("decision_threshold", 0.5)
            if bundle.get("ensemble_enabled"):
                _ngram_vectorizer = bundle.get("ngram_vectorizer")
                _ngram_clf = bundle.get("ngram_clf")
                _ensemble_lgbm_weight = bundle.get("ensemble_lgbm_weight", 1.0)
        else:
            _model = bundle
            _decision_threshold = 0.5
        ensemble_note = " + n-gram ensemble" if _ngram_vectorizer is not None else ""
        log.info("Model loaded from %s (decision_threshold=%.2f%s)",
                 model_path, _decision_threshold, ensemble_note)
    except FileNotFoundError:
        _model_load_error = f"Model file not found at {model_path}. Run training first."
        log.error(_model_load_error)
    except Exception as e:  # noqa: BLE001 - deliberately broad at the boundary, logged
        _model_load_error = f"Failed to load model: {e}"
        log.exception("Model load failed")


load_model()


def _predict_proba(feats_dict: dict, url: str) -> float:
    """
    Returns the phishing-class probability for one URL, combining the
    lexical-feature model with the n-gram model when the ensemble is enabled.
    """
    X = pd.DataFrame([feats_dict])
    lgbm_proba = float(_model.predict_proba(X)[0, 1])
    if _ngram_vectorizer is not None and _ngram_clf is not None:
        ngram_vec = _ngram_vectorizer.transform([url])
        ngram_proba = float(_ngram_clf.predict_proba(ngram_vec)[0, 1])
        return _ensemble_lgbm_weight * lgbm_proba + (1 - _ensemble_lgbm_weight) * ngram_proba
    return lgbm_proba


class URLInput(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("url must not be empty")
        if len(v) > config.MAX_URL_LENGTH:
            raise ValueError(f"url exceeds max length of {config.MAX_URL_LENGTH}")
        return v


class PredictionResponse(BaseModel):
    is_phishing: bool
    confidence: float
    url_length: int
    source: str = "model"  # "model" or "allowlist" - which decided the verdict


@app.get("/health")
def health():
    """
    Honest health check. Returns 503 if the model isn't usable, so load
    balancers stop routing traffic here.
    """
    checks = {
        "model_loaded": _model is not None,
        "model_load_error": _model_load_error,
    }
    if config.KAFKA_ENABLED:
        checks["kafka_consumer_alive"] = _kafka_consumer_alive.is_set()

    healthy = checks["model_loaded"] and (not config.KAFKA_ENABLED or checks["kafka_consumer_alive"])
    if not healthy:
        raise HTTPException(status_code=503, detail=checks)
    return {"status": "ok", **checks}


@app.get("/metrics")
def metrics():
    """
    Prediction counters since the server started. Counters reset on restart.
    Useful for spotting traffic spikes, error rates, and the phishing ratio.
    """
    total = (
        _prediction_counts["phishing"]
        + _prediction_counts["benign"]
        + _prediction_counts["allowlist"]
    )
    return {
        "uptime_seconds": round(time.time() - _start_time, 1),
        "model_loaded": _model is not None,
        "decision_threshold": _decision_threshold,
        "ensemble_enabled": _ngram_vectorizer is not None,
        "total_predictions": total,
        "phishing": _prediction_counts["phishing"],
        "benign": _prediction_counts["benign"],
        "allowlist": _prediction_counts["allowlist"],
        "errors": _prediction_counts["errors"],
        "streamed": _prediction_counts["streamed"],
    }


@app.post("/predict", response_model=PredictionResponse)
@limiter.limit(f"{config.RATE_LIMIT_PER_MINUTE}/minute")
def predict_url(request: Request, input: URLInput, _auth: None = Security(require_api_key)):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not available: {_model_load_error or 'unknown load failure'}",
        )
    try:
        feats = extract_features(input.url)

        # Allowlist check happens BEFORE the model runs. The model has weak
        # signal on bare root domains, so known-good sites bypass it.
        try:
            parsed = urlparse(input.url if "//" in input.url else f"//{input.url}")
            host = parsed.hostname or ""
        except ValueError:
            host = ""

        if is_known_safe_domain(host):
            _prediction_counts["allowlist"] += 1
            return PredictionResponse(
                is_phishing=False,
                confidence=1.0,
                url_length=feats.url_length,
                source="allowlist",
            )

        proba = _predict_proba(feats.to_dict(), input.url)
        pred = int(proba >= _decision_threshold)
    except Exception as e:  # noqa: BLE001 - never leak a raw traceback to the client
        _prediction_counts["errors"] += 1
        log.exception("Prediction failed for input url (length=%d)", len(input.url))
        raise HTTPException(status_code=500, detail="Internal error during prediction") from e

    _prediction_counts["phishing" if pred else "benign"] += 1
    return PredictionResponse(
        is_phishing=bool(pred),
        confidence=round(proba, 4),
        url_length=feats.url_length,
        source="model",
    )


# --- Optional streaming consumer, config-gated and self-reporting ---
def _consume_live_urls():
    """
    Background Kafka consumer. Only starts if enabled via config, reports
    liveness through _kafka_consumer_alive, and retries with backoff.
    """
    from kafka import KafkaConsumer  # imported lazily; not a hard dependency

    backoff = 5
    while True:
        try:
            consumer = KafkaConsumer(
                config.KAFKA_TOPIC,
                bootstrap_servers=config.KAFKA_BROKER,
                value_deserializer=lambda m: m.decode("utf-8"),
            )
            _kafka_consumer_alive.set()
            log.info("Kafka consumer connected, listening on topic '%s'", config.KAFKA_TOPIC)
            for msg in consumer:
                if _model is None:
                    continue
                url = msg.value
                feats = extract_features(url)
                proba = _predict_proba(feats.to_dict(), url)
                pred = int(proba >= _decision_threshold)
                _prediction_counts["streamed"] += 1
                log.info("live_prediction is_phishing=%s conf=%.3f url=%.80s",
                         bool(pred), proba, url)
        except Exception:  # noqa: BLE001
            _kafka_consumer_alive.clear()
            log.exception("Kafka consumer error, retrying in %ds", backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)


if config.KAFKA_ENABLED:
    threading.Thread(target=_consume_live_urls, daemon=True).start()