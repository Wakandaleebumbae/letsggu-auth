import httpx
import hmac
import hashlib
import json
import logging
from models.schemas import CallbackRequest, EventType
from typing import Optional

logger = logging.getLogger(__name__)

class CallbackService:
    def __init__(self, timeout: int = 30, secret_key: str = "LetsGGuSecretKeyForCallback123456789"):
        self.timeout = timeout
        self.secret_key = secret_key  # HMAC 서명용 시크릿 키 추가
        self.client = httpx.AsyncClient(timeout=timeout)
    
    def _generate_hmac_signature(self, job_id: str, callback_data: CallbackRequest) -> str:
        """HMAC-SHA256 서명 생성 (Spring 방식과 동일)"""
        try:
            # Spring에서 사용하는 페이로드 형식: jobId + requestBody (JSON)
            request_body_json = json.dumps(callback_data.dict(), separators=(',', ':'))
            payload = job_id + request_body_json
            
            logger.debug(f"HMAC payload for job {job_id}: {payload}")
            
            # HMAC-SHA256 서명 생성
            signature = hmac.new(
                self.secret_key.encode('utf-8'),
                payload.encode('utf-8'),
                hashlib.sha256
            ).hexdigest()
            
            logger.debug(f"Generated HMAC signature for job {job_id}: {signature}")
            return signature
            
        except Exception as e:
            logger.error(f"Failed to generate HMAC signature for job {job_id}: {str(e)}")
            raise
    
    async def send_callback(
        self, 
        callback_url: str, 
        job_id: str, 
        event_type: EventType, 
        verified: bool
    ) -> bool:
        """Spring 서버로 콜백 전송"""
        try:
            callback_data = CallbackRequest(
                job_id=job_id,
                event_type=event_type,
                verified=verified
            )
            
            # HMAC 서명 생성
            signature = self._generate_hmac_signature(job_id, callback_data)
            
            logger.info(f"Sending callback to {callback_url} for job {job_id}: {event_type}")
            
            # 헤더에 HMAC 서명 추가
            headers = {
                'Content-Type': 'application/json',
                'X-Callback-Signature': signature  # 요구하는 변수명? 
            }
            
            response = await self.client.post(
                callback_url,
                json=callback_data.dict(),
                headers=headers
            )
            
            if response.status_code == 200:
                logger.info(f"Callback sent successfully for job {job_id}")
                return True
            else:
                logger.warning(f"Callback failed with status {response.status_code} for job {job_id}")
                logger.warning(f"Response: {response.text}")
                return False
                
        except httpx.TimeoutException:
            logger.error(f"Callback timeout for job {job_id} to {callback_url}")
            return False
        except httpx.RequestError as e:
            logger.error(f"Callback request error for job {job_id}: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error sending callback for job {job_id}: {str(e)}")
            return False
    
    async def close(self):
        """HTTP 클라이언트 종료"""
        await self.client.aclose()
    
    def __del__(self):
        """소멸자에서 클라이언트 정리"""
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self.close())
        except:
            pass