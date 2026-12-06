"""Request/response models with validation (Pydantic)."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class GenerationOptions(BaseModel):
    """Optional sampling controls. Anything left out uses the server default."""
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(None, ge=0, le=500)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0)
    max_new_tokens: Optional[int] = Field(None, ge=1, le=2048)
    repetition_penalty: Optional[float] = Field(None, ge=1.0, le=2.0)


class ChatRequest(GenerationOptions):
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    message: str = Field("", max_length=10000)
    regenerate: bool = False
    # Optional: used only to restore a session the server has forgotten (restart / cold start).
    history: List[Turn] = Field(default_factory=list, max_length=60)
    stream: bool = True


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    finish_reason: str
    new_tokens: int


class GenerateRequest(GenerationOptions):
    prompt: str = Field(min_length=1, max_length=10000)
    stream: bool = False


class GenerateResponse(BaseModel):
    text: str
    finish_reason: str
    new_tokens: int
