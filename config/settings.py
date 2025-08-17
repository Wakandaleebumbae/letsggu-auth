from pydantic import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # API 설정
    API_TITLE: str = "Image Authentication API"
    API_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # 모델 설정
    MODEL_PATH: str = "keras_Model.h5"
    LABELS_PATH: str = "labels.txt"
    
    # 이미지 처리 설정
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_IMAGE_TYPES: list = ["image/jpeg", "image/png", "image/jpg"]
    
    # 콜백 설정
    CALLBACK_TIMEOUT: int = 30
    CALLBACK_RETRY_COUNT: int = 3
    
    # 로깅 설정
    LOG_LEVEL: str = "INFO"
    
    # Redis 설정 (향후 확장용)
    REDIS_HOST: Optional[str] = None
    REDIS_PORT: Optional[int] = None
    REDIS_PASSWORD: Optional[str] = None
    
    # 보안 설정
    SECRET_KEY: str = "your-secret-key-change-this-in-production"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# 전역 설정 인스턴스
settings = Settings()