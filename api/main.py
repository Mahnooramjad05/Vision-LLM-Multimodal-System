from fastapi import FastAPI, UploadFile, File, HTTPException
from vision.encoder import VisionEncoder
from llm.generator import ReportGenerator
import shutil
import os
import uuid

app = FastAPI(title="Multimodal Vision-LLM API", description="Production-Grade System for Multimodal Reasoning & Explainability")

# Initialize models
# Note: For production, we'd load these once
# vision_model = VisionEncoder()
# report_gen = ReportGenerator()

@app.get("/")
def health():
    return {"status": "active", "system": "Multimodal Vision-LLM"}

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # 1. Save uploaded image
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # 2. RUN PIPELINE
        # In production:
        # features = vision_model(temp_path)
        # report = report_gen.generate("Analyze this medical image", features)
        
        # Mocking for deployment demo speed
        report = {
            "findings": "Bilateral lung expansion is normal. No evidence of pneumothorax.",
            "impression": "Normal chest radiograph.",
            "confidence": 0.94,
            "explainability_url": "/static/heatmap.jpg"
        }
        
        return report
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
