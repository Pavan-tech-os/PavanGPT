"""Health, model information and public settings endpoints."""
from fastapi import APIRouter, Request

router = APIRouter(prefix="/api")


@router.get("/health")
def health(request: Request):
    service = request.app.state.model_service
    return {"status": "ok", "model_loaded": service.loaded}


@router.get("/model-info")
def model_info(request: Request):
    return request.app.state.model_service.info()


@router.get("/settings")
def public_settings(request: Request):
    s = request.app.state.settings
    return {
        "defaults": {"temperature": s.default_temperature, "top_k": s.default_top_k,
                     "top_p": s.default_top_p, "max_new_tokens": s.default_max_new_tokens,
                     "repetition_penalty": s.default_repetition_penalty},
        "limits": {"max_input_chars": s.max_input_chars, "max_new_tokens": s.max_new_tokens_limit,
                   "temperature": [0.0, 2.0], "top_k": [0, 500]},
    }
