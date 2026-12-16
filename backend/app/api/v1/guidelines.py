from fastapi import APIRouter, Query
from typing import List, Dict, Any
from app.services.guideline_service import GuidelineService

router = APIRouter()

@router.get("/search")
async def search_guidelines(q: str = Query("", description="Medical topic or symptom keyword")):
    """Search indexed ACC/AHA and ESC Clinical Guidelines for cardiology evidence."""
    return GuidelineService.search_guidelines(q)
