# 수정된 버전 - DepthwiseConv2D 호환성 문제 해결
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import DepthwiseConv2D
from PIL import Image, ImageOps
import numpy as np
import io
import logging
from fastapi import UploadFile, HTTPException
from models.schemas import PredictionResult

logger = logging.getLogger(__name__)

class ImageProcessingService:
    def __init__(self):
        self.model = None
        self.class_names = None
        self.model_loaded = False
        
        # Disable scientific notation for clarity
        np.set_printoptions(suppress=True)
    
    def load_model(self):
        """모델과 클래스 라벨 로드 - 호환성 문제 해결"""
        try:
            # 커스텀 객체 정의 - groups 매개변수 제거
            def custom_depthwise_conv2d(**config):
                config.pop('groups', None)  # 호환되지 않는 매개변수 제거
                return DepthwiseConv2D(**config)
            
            # 커스텀 객체를 사용하여 모델 로드
            self.model = load_model(
                "keras_Model.h5", 
                custom_objects={'DepthwiseConv2D': custom_depthwise_conv2d},
                compile=False
            )
            
            # Load the labels
            with open("labels.txt", "r", encoding='utf-8') as f:
                self.class_names = f.readlines()
            
            self.model_loaded = True
            logger.info("Model and labels loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise Exception(f"Model loading failed: {str(e)}")
    
    async def process_image(self, file: UploadFile) -> PredictionResult:
        """이미지 처리 및 예측"""
        if not self.model_loaded:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        try:
            # 파일 검증
            if not file.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="File must be an image")
            
            # 이미지 읽기
            image_bytes = await file.read()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            # 이미지 전처리
            processed_image = self._preprocess_image(image)
            
            # 예측 수행
            prediction = self.model.predict(processed_image)
            
            # 결과 해석
            result = self._interpret_prediction(prediction)
            
            logger.info(f"Prediction completed: {result.class_name} with confidence {result.confidence_score}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Image processing failed: {str(e)}")
    
    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """이미지 전처리"""
        # Create the array of the right shape to feed into the keras model
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        
        # Resizing the image to be at least 224x224 and then cropping from the center
        size = (224, 224)
        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        
        # Turn the image into a numpy array
        image_array = np.asarray(image)
        
        # Normalize the image
        normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
        
        # Load the image into the array
        data[0] = normalized_image_array
        
        return data
    
    def _interpret_prediction(self, prediction: np.ndarray) -> PredictionResult:
        """예측 결과 해석 및 검증 로직"""
        # 가장 높은 확률의 클래스 찾기
        index = np.argmax(prediction)
        class_name = self.class_names[index].strip()
        confidence_score = float(prediction[0][index])
        
        # 모든 클래스별 확률
        class_probabilities = {
            f"class_{i+1}": float(prediction[0][i]) 
            for i in range(len(prediction[0]))
        }
        
        # 검증 로직
        verified = self._verify_result(prediction[0], index)
        
        return PredictionResult(
            class_name=class_name,
            confidence_score=confidence_score,
            verified=verified,
            raw_predictions=prediction[0].tolist()
        )
    
    def _verify_result(self, predictions: np.ndarray, predicted_index: int) -> bool:
        """
        검증 로직:
        - Class 1과 2가 80% 이상일 때 '성공'
        - 그 외 (Class 3이 더 크거나, Class 1,2가 80% 미만)일 때 '인증실패'
        """
        try:
            class1_confidence = predictions[0]  # Class 1 (index 0)
            class2_confidence = predictions[1]  # Class 2 (index 1)
            
            # Class 3가 있는지 확인
            class3_confidence = predictions[2] if len(predictions) > 2 else 0.0
            
            # Class 1 또는 Class 2가 80% 이상이면 성공
            if class1_confidence >= 0.8 or class2_confidence >= 0.8:
                return True
            
            # Class 3이 Class 1, 2보다 크면 실패
            if class3_confidence > max(class1_confidence, class2_confidence):
                return False
            
            # Class 1, 2가 모두 80% 미만이면 실패
            if class1_confidence < 0.8 and class2_confidence < 0.8:
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in verification logic: {str(e)}")
            return False