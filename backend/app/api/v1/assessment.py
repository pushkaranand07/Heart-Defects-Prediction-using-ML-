from fastapi import APIRouter, HTTPException
import time
import uuid
from app.models.schemas import (
    AssessmentRequest, AssessmentResponse, ModelLaboratoryReport
)
from app.services.ml_service import MLService
from app.services.clinical_engine import ClinicalDecisionEngine
from app.services.explainability import ExplainabilityService
from app.services.patient_service import PatientService
from app.services.report_service import ReportService

router = APIRouter()

ml_service = MLService.get_instance()
explain_service = ExplainabilityService(ml_service)
patient_service = PatientService.get_instance()

@router.post("/assess", response_model=AssessmentResponse)
async def assess_patient(req: AssessmentRequest):
    """
    Perform multi-modal cardiovascular risk assessment, clinical rule audit,
    local SHAP attribution, and counterfactual simulation.
    """
    try:
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        aid = f"HG-AS-{uuid.uuid4().hex[:8]}"

        # 1. Run ML Prediction & Uncertainty Analysis
        pred_res = ml_service.predict_assessment(req)

        # 2. Run Local Explainability & Counterfactuals
        contributors = explain_service.compute_local_contributors(
            pred_res["feature_df"], pred_res["calibrated_risk"]
        )
        counterfactuals = explain_service.compute_counterfactuals(
            req, pred_res["calibrated_risk"]
        )

        # 3. Run Deterministic Clinical Engine
        flags, triage_actions, citations = ClinicalDecisionEngine.run_full_clinical_audit(req)

        # 4. Generate Clinical Summary
        raw_res_dict = {
            "assessment_id": aid,
            "timestamp": ts,
            "patient_id": req.demographics.patient_id or "HG-NEW",
            "patient_name": req.demographics.name or "Anonymous Patient",
            "model_used": pred_res["model_used"],
            "model_version": pred_res["model_version"],
            "raw_probability": pred_res["raw_probability"],
            "calibrated_risk": pred_res["calibrated_risk"],
            "risk_category": pred_res["risk_category"],
            "confidence_interval": pred_res["confidence_interval"],
            "uncertainty_score": pred_res["uncertainty_score"],
            "is_out_of_distribution": pred_res["is_out_of_distribution"],
            "ood_reason": pred_res["ood_reason"],
            "top_contributors": [c.model_dump() for c in contributors],
            "counterfactuals": [cf.model_dump() for cf in counterfactuals],
            "clinical_flags": [f.model_dump() for f in flags],
            "triage_actions": [t.model_dump() for t in triage_actions],
            "evidence_citations": [cit.model_dump() for cit in citations]
        }
        clinical_summary = ReportService.generate_clinical_summary_text(raw_res_dict)
        raw_res_dict["clinical_summary"] = clinical_summary

        # 5. Persist to Clinical Database & Audit Log
        patient_service.save_assessment_record(raw_res_dict)

        return AssessmentResponse(**raw_res_dict)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {str(e)}")

@router.get("/models/laboratory", response_model=ModelLaboratoryReport)
async def get_model_laboratory():
    """Retrieve prospective model comparison metrics, calibration curves, and feature importance."""
    return ml_service.get_laboratory_report()
