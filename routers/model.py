import tensorflow as tf
import numpy as np
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel
from typing import List
from interfaces.interfaces import sanitize_request

from core.Classifier import Classifier

router_model = APIRouter()

class InferenceRequest(BaseModel):
    input_data: List[float]  # Expects a list of 10 floats
    
    class Config:
        json_schema_extra = {
            "example": {
                "input_data": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            }
        }

class InferenceResponse(BaseModel):
    prediction: int
    confidence: float
    probability: float

# # ============================================
# # API Endpoints
# # ============================================

@router_model.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "framework": "TensorFlow",
        "version": tf.__version__
    }


@router_model.post("/predict", response_model=InferenceResponse)
async def predict(request: InferenceRequest):
    if sanitize_request() == None:
        return
    
    InferenceResponse
    classifier = CanopyClassifier()
    response = classifier.canopy(request.input_data)
    return response