from pydantic import BaseModel
from enum import Enum
from typing import Optional

class EventType(str, Enum):
    """Spring에서 기대하는 이벤트 타입 - Spring의 VerificationEventType과 매칭"""
    PROGRESS = "PROGRESS"    # Spring의 PROGRESS
    COMPLETED = "COMPLETED"  # Spring의 COMPLETED
    FAILED = "FAILED"        # Spring의 FAILED

class AnalyzeRequest(BaseModel):
    """Spring에서 받을 요청 모델"""
    job_id: str
    image_url: str
    callback_url: str

class CallbackRequest(BaseModel):
    """Spring으로 보낼 콜백 요청 모델"""
    job_id: str
    event_type: EventType
    verified: bool

class PredictionResult(BaseModel):
    """예측 결과 모델"""
    class_name: str
    confidence_score: float
    verified: bool
    raw_predictions: list

