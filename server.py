from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from pydantic import BaseModel, Field

# ===== FastAPI App =====
app = FastAPI(
    title="Embedding Vector API",
    description="Simple embedding service for text to vector conversion",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Initialize Model =====
@lru_cache(maxsize=1)
def get_model():
    model = SentenceTransformer("intfloat/multilingual-e5-base")
    return model

# ===== Pydantic Models =====
class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="Text to embed")

class EmbedResponse(BaseModel):
    embedding: list[float]
    query: str
    dimension: int

# ===== Helper Functions =====
def generate_embedding(text: str) -> list[float]:
    """สร้าง embedding ด้วย model"""
    model = get_model()
    embedding = model.encode(text, convert_to_tensor=False).tolist()
    return embedding

# ===== API Endpoints =====
@app.get("/")
async def root():
    return {
        "message": "Embedding Vector API",
        "version": "1.0.0",
        "endpoints": {
            "POST /embed": "Generate embedding for text",
            "GET /health": "Health check"
        }
    }

@app.post("/embed", response_model=EmbedResponse)
async def create_embedding(request: EmbedRequest):
    """
    สร้าง embedding จากข้อความ

    - **text**: ข้อความที่ต้องการแปลงเป็น embedding

    Returns embedding vector
    """
    query = request.text.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    # Generate embedding with model
    try:
        embedding = generate_embedding(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return EmbedResponse(
        embedding=embedding,
        query=query,
        dimension=len(embedding)
    )

@app.get("/health")
async def health():
    """ตรวจสอบสถานะของ model"""
    model_ok = False

    # Check Model
    try:
        model = get_model()
        model_ok = model is not None
    except:
        pass

    status = "healthy" if model_ok else "unhealthy"

    return {
        "status": status,
        "model": model_ok
    }

@app.on_event("startup")
async def startup_event():
    """Startup tasks"""
    get_model()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3333)
