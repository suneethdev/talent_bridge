from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from rag import init_rag, rag_chat
from pydantic import BaseModel
import os
import uuid
from datetime import datetime


UPLOAD_DIR       = "./uploads"
ALLOWED_TYPES    = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
}
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc"}
MAX_FILE_SIZE_MB  = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
# ── Response schema ───────────────────────────────────────────────────────────
class UploadResponse(BaseModel):
    status: str
    message: str
    filename: str
    file_id: str
    size_kb: float


app = FastAPI()

# Allow CORS for your React app
origins = [
    "http://localhost:5173",  # React dev server
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,      # or ["*"] to allow all
    allow_credentials=True,
    allow_methods=["*"],        # GET, POST, PUT, DELETE, etc
    allow_headers=["*"],        # Allow all headers
)

@app.get("/")
def home():
    from database import check_db
    check_db()
    return { "success": True, "message": "Service available."}


@app.get("/chat")
def chat(q: str | None = None):
    init_rag()
    reply = rag_chat(
        user_message=q,
        session_id="default",
    )
    return { "success": True, "message": reply }


@app.post("/upload", response_model=UploadResponse)
async def upload_resume(file: UploadFile = File(...)):
    """
    Accepts a resume file (PDF or DOCX), validates it,
    and saves it to the ./uploads/ directory with a unique name.
    """

    # ── Validate file extension ───────────────────────────────────────────────
    original_name = file.filename or "resume"
    ext = os.path.splitext(original_name)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{ext}'. Only PDF and DOCX are accepted."
        )

    # ── Read file content ─────────────────────────────────────────────────────
    content = await file.read()

    # ── Validate file size ────────────────────────────────────────────────────
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum allowed size is {MAX_FILE_SIZE_MB}MB."
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    # ── Generate unique filename ──────────────────────────────────────────────
    # Format: resume_<uuid>_<timestamp><ext>
    file_id   = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = f"resume_{file_id}_{timestamp}{ext}"
    save_path = os.path.join(UPLOAD_DIR, safe_name)

    # ── Save file to disk ─────────────────────────────────────────────────────
    try:
        with open(save_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save file: {str(e)}"
        )

    size_kb = round(len(content) / 1024, 1)
    print(f"   📄 Resume saved: {safe_name} ({size_kb} KB)")

    return UploadResponse(
        status="success",
        message=f"Resume uploaded successfully! Our AI will analyze it shortly.",
        filename=safe_name,
        file_id=file_id,
        size_kb=size_kb,
    )