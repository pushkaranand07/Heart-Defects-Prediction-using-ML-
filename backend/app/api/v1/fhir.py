from fastapi import APIRouter, HTTPException
from typing import Dict, Any
from app.models.schemas import FHIRImportRequest, AssessmentRequest
from app.services.fhir_service import FHIRService
from app.services.patient_service import PatientService

router = APIRouter()
patient_service = PatientService.get_instance()

@router.post("/import", response_model=AssessmentRequest)
async def import_fhir_bundle(req: FHIRImportRequest):
    """Parse and transform a FHIR JSON Bundle into a typed HeartGuard AssessmentRequest."""
    try:
        parsed_req = FHIRService.parse_fhir_bundle(req.fhir_bundle)
        return parsed_req
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse FHIR bundle: {str(e)}")

@router.get("/sample-bundle")
async def get_sample_fhir_bundle():
    """Returns a realistic sample FHIR Patient bundle for testing."""
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "FHIR-PAT-009",
                    "name": [{"given": ["Suresh"], "family": "Menon"}],
                    "gender": "male",
                    "birthDate": "1968-04-12"
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8480-6", "display": "Systolic blood pressure"}]},
                    "valueQuantity": {"value": 144.0, "unit": "mmHg"}
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2093-3", "display": "Cholesterol in Serum"}]},
                    "valueQuantity": {"value": 235.0, "unit": "mg/dL"}
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "13457-7", "display": "LDL Cholesterol"}]},
                    "valueQuantity": {"value": 152.0, "unit": "mg/dL"}
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8867-4", "display": "Heart rate"}]},
                    "valueQuantity": {"value": 138.0, "unit": "bpm"}
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {"text": "Essential Hypertension"}
                }
            }
        ]
    }
