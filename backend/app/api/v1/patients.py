from fastapi import APIRouter, HTTPException
from typing import List
from app.models.schemas import PatientSummaryItem, PatientFullProfile
from app.services.patient_service import PatientService

router = APIRouter()
patient_service = PatientService.get_instance()

@router.get("/patients", response_model=List[PatientSummaryItem])
async def list_patients():
    """List all registered patients and latest cardiovascular status."""
    return patient_service.list_patients()

@router.get("/patients/{patient_id}", response_model=PatientFullProfile)
async def get_patient_profile(patient_id: str):
    """Retrieve comprehensive patient profile, longitudinal biomarkers, and past assessments."""
    profile = patient_service.get_patient_profile(patient_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found.")
    return profile
