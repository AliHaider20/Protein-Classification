"""
FastAPI application for real-time inference.
"""

import io
import numpy as np
from pathlib import Path
from typing import List, Optional
import torch
import cv2
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from config import APIConfig, InferenceConfig
from inference.inference import SegmentationInference, PostProcessor


# ==================== MODELS ====================
class InferenceRequest(BaseModel):
    """Request model for batch inference."""
    threshold: float = 0.5
    min_area: int = 10
    use_watershed: bool = True


class InferenceResponse(BaseModel):
    """Response model for inference."""
    num_instances: int
    mask_shape: tuple
    masks_url: str


# ==================== GLOBAL STATE ====================
inference_engine = None


# ==================== FASTAPI APP ====================
def create_app():
    """Create FastAPI application."""
    app = FastAPI(
        title="Cell & Nucleus Segmentation API",
        description="Instance segmentation for cell and nucleus images",
        version="1.0.0",
    )
    
    global inference_engine
    
    # ==================== STARTUP SHUTDOWN ====================
    @app.on_event("startup")
    async def startup_event():
        """Initialize inference engine."""
        global inference_engine
        
        try:
            model_path = InferenceConfig.model_path
            
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            inference_engine = SegmentationInference(
                model_path=str(model_path),
                device=InferenceConfig.device,
                use_onnx=InferenceConfig.use_onnx,
            )
            
            print("✓ Inference engine initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize inference engine: {e}")
            raise
    
    # ==================== HEALTH CHECK ====================
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        if inference_engine is None:
            raise HTTPException(status_code=503, detail="Inference engine not ready")
        
        return {"status": "healthy", "model": "segmentation"}
    
    # ==================== SINGLE IMAGE INFERENCE ====================
    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        threshold: float = 0.5,
        min_area: int = 10,
    ):
        """
        Run segmentation on single image.
        
        Args:
            file: Input image file
            threshold: Confidence threshold
            min_area: Minimum instance area to keep
        
        Returns:
            Instance mask and metadata
        """
        if inference_engine is None:
            raise HTTPException(status_code=503, detail="Inference engine not ready")
        
        try:
            # Read image
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            image_np = np.array(image)
            
            # Run inference
            predictions = inference_engine.inference(image_np)
            
            # Post-process
            post_processor = PostProcessor()
            instance_mask, num_instances = post_processor.extract_instances(
                predictions['mask'][0],
                boundary=predictions['boundary'][0],
                distance=predictions['distance'][0],
                min_area=min_area,
                threshold=threshold,
            )
            
            # Optional watershed refinement
            # instance_mask = post_processor.refine_with_watershed(
            #     predictions['mask'][0],
            #     distance=predictions['distance'][0],
            #     boundary=predictions['boundary'][0],
            # )
            
            # Prepare response
            response_data = {
                "num_instances": int(num_instances),
                "mask_shape": list(instance_mask.shape),
                "instances": instance_mask.tolist(),
                "confidence_map": predictions['mask'][0].tolist(),
            }
            
            return JSONResponse(content=response_data)
        
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    
    # ==================== BATCH INFERENCE ====================
    @app.post("/predict_batch")
    async def predict_batch(
        files: List[UploadFile] = File(...),
        threshold: float = 0.5,
        min_area: int = 10,
    ):
        """
        Run segmentation on batch of images.
        
        Args:
            files: List of image files
            threshold: Confidence threshold
            min_area: Minimum instance area to keep
        
        Returns:
            List of instance masks
        """
        if inference_engine is None:
            raise HTTPException(status_code=503, detail="Inference engine not ready")
        
        results = []
        post_processor = PostProcessor()
        
        for file in files:
            try:
                # Read image
                contents = await file.read()
                image = Image.open(io.BytesIO(contents)).convert('RGB')
                image_np = np.array(image)
                
                # Run inference
                predictions = inference_engine.inference(image_np)
                
                # Post-process
                instance_mask, num_instances = post_processor.extract_instances(
                    predictions['mask'][0],
                    min_area=min_area,
                    threshold=threshold,
                )
                
                results.append({
                    "filename": file.filename,
                    "num_instances": int(num_instances),
                    "mask_shape": list(instance_mask.shape),
                })
            
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "error": str(e),
                })
        
        return {"results": results}
    
    # ==================== INFO ENDPOINTS ====================
    @app.get("/info")
    async def info():
        """Get API information."""
        return {
            "api_name": "Cell & Nucleus Segmentation API",
            "version": "1.0.0",
            "model": "Hybrid ResNet50 + FPN",
            "input_size": InferenceConfig.input_size,
            "device": InferenceConfig.device,
        }
    
    @app.get("/config")
    async def config():
        """Get inference configuration."""
        return {
            "threshold": InferenceConfig.confidence_threshold,
            "min_mask_area": InferenceConfig.min_mask_area,
            "nms_threshold": InferenceConfig.nms_threshold,
            "use_onnx": InferenceConfig.use_onnx,
        }
    
    # ==================== DOCUMENTATION ====================
    @app.get("/docs")
    async def docs():
        """Get API documentation."""
        return {
            "endpoints": [
                {
                    "path": "/health",
                    "method": "GET",
                    "description": "Health check",
                },
                {
                    "path": "/predict",
                    "method": "POST",
                    "description": "Segmentation on single image",
                    "parameters": {
                        "file": "Image file (PNG, JPG, etc.)",
                        "threshold": "Confidence threshold (0-1)",
                        "min_area": "Minimum instance area (pixels)",
                    },
                },
                {
                    "path": "/predict_batch",
                    "method": "POST",
                    "description": "Segmentation on batch of images",
                },
                {
                    "path": "/info",
                    "method": "GET",
                    "description": "API information",
                },
            ]
        }
    
    return app


# ==================== MAIN ====================
if __name__ == "__main__":
    app = create_app()
    
    uvicorn.run(
        app,
        host=APIConfig.host,
        port=APIConfig.port,
        workers=APIConfig.workers,
        reload=APIConfig.reload,
    )
