from fastapi import FastAPI, File, Form, HTTPException, BackgroundTasks, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
import httpx
import io
from PIL import Image
from models.schemas import AnalyzeRequest, CallbackRequest, EventType, PredictionResult
from services.image_service import ImageProcessingService
from services.callback_service import CallbackService

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Image Authentication API", version="1.0.0")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 서비스 인스턴스
image_service = ImageProcessingService()
callback_service = CallbackService()

@app.on_event("startup")
async def startup_event():
    """애플리케이션 시작 시 모델 로드"""
    try:
        image_service.load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise e

@app.post("/analyze")
async def analyze_image(
    request: AnalyzeRequest,
    background_tasks: BackgroundTasks
):
    """Spring에서 이미지 분석 요청을 받는 엔드포인트"""
    try:
        logger.info(f"Received analyze request for job: {request.job_id}")
        logger.info(f"Image URL: {request.image_url}")
        logger.info(f"Callback URL: {request.callback_url}")
        
        # 즉시 PROGRESS 콜백 전송 (분석 시작)
        await callback_service.send_callback(
            callback_url=request.callback_url,
            job_id=request.job_id,
            event_type=EventType.PROGRESS,
            verified=False
        )
        
        # 백그라운드에서 이미지 분석 처리
        background_tasks.add_task(
            process_image_analysis, 
            request.job_id, 
            request.image_url, 
            request.callback_url
        )
        
        return {
            "message": "Analysis started", 
            "job_id": request.job_id,
            "status": "processing"
        }
        
    except Exception as e:
        logger.error(f"Error starting analysis for job {request.job_id}: {str(e)}")
        
        # 실패 콜백 전송
        await callback_service.send_callback(
            callback_url=request.callback_url,
            job_id=request.job_id,
            event_type=EventType.FAILED,
            verified=False
        )
        
        raise HTTPException(status_code=500, detail="Failed to start analysis")

async def process_image_analysis(job_id: str, image_url: str, callback_url: str):
    """백그라운드에서 실제 이미지 분석 수행"""
    try:
        logger.info(f"Starting image analysis for job: {job_id}")
        
        # 1. 이미지 다운로드
        async with httpx.AsyncClient(timeout=30.0) as client:
            logger.info(f"Downloading image from: {image_url}")
            response = await client.get(image_url)
            
            if response.status_code != 200:
                raise Exception(f"Failed to download image: {response.status_code}")
            
            image_data = response.content
            logger.info(f"Image downloaded successfully, size: {len(image_data)} bytes")
        
        # 2. 이미지를 PIL Image로 변환
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        logger.info(f"Image converted to PIL format: {image.size}")
        
        # 3. 이미지 분석 수행 (기존 ImageProcessingService 사용)
        result = await analyze_pil_image(image)
        
        logger.info(f"Analysis completed: {result.class_name}, confidence: {result.confidence_score}, verified: {result.verified}")
        
        # 4. 성공 콜백 전송
        success = await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=EventType.COMPLETED,
            verified=result.verified
        )
        
        if success:
            logger.info(f"Image analysis completed successfully for job: {job_id}")
        else:
            logger.warning(f"Failed to send completion callback for job: {job_id}")
            
    except Exception as e:
        logger.error(f"Image analysis failed for job {job_id}: {str(e)}")
        
        # 실패 콜백 전송
        await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=EventType.FAILED,
            verified=False
        )

async def analyze_pil_image(image: Image.Image) -> PredictionResult:
    """PIL Image 객체를 받아서 분석하는 함수"""
    try:
        if not image_service.model_loaded:
            raise Exception("Model not loaded")
        
        # 이미지 전처리
        processed_image = image_service._preprocess_image(image)
        
        # 예측 수행
        prediction = image_service.model.predict(processed_image)
        
        # 결과 해석
        result = image_service._interpret_prediction(prediction)
        
        return result
        
    except Exception as e:
        logger.error(f"Error in image analysis: {str(e)}")
        raise Exception(f"Image analysis failed: {str(e)}")

# 기존 엔드포인트도 유지 (테스트용)
@app.post("/process-image")
async def process_image_upload(
    background_tasks: BackgroundTasks,
    job_id: str = Form(...),
    callback_url: str = Form(...),
    file: UploadFile = File(...)
):
    """파일 업로드 방식의 이미지 처리 엔드포인트 (테스트용)"""
    try:
        logger.info(f"Processing uploaded image for job_id: {job_id}")
        
        # 시작 알림 전송 (PROGRESS)
        await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=EventType.PROGRESS,
            verified=False
        )
        
        # 백그라운드에서 이미지 처리
        background_tasks.add_task(
            process_uploaded_image_background,
            job_id,
            callback_url,
            file
        )
        
        return {
            "job_id": job_id,
            "status": "processing",
            "message": "Image processing started"
        }
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=EventType.FAILED,
            verified=False
        )
        raise HTTPException(status_code=500, detail=str(e))

async def process_uploaded_image_background(job_id: str, callback_url: str, file: UploadFile):
    """업로드된 파일을 처리하는 백그라운드 함수"""
    try:
        # 이미지 처리 및 예측
        result = await image_service.process_image(file)
        
        # 결과에 따른 콜백 전송
        event_type = EventType.COMPLETED if result.verified else EventType.FAILED
        
        await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=event_type,
            verified=result.verified
        )
            
        logger.info(f"Image processing completed for job_id: {job_id}, verified: {result.verified}")
        
    except Exception as e:
        logger.error(f"Error in background processing: {str(e)}")
        await callback_service.send_callback(
            callback_url=callback_url,
            job_id=job_id,
            event_type=EventType.FAILED,
            verified=False
        )

@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    return {
        "status": "healthy", 
        "service": "image-authenitcation-api",
        "model_loaded": image_service.model_loaded
    }

@app.on_event("shutdown")
async def shutdown_event():
    """앱 종료시 리소스 정리"""
    await callback_service.close()

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)