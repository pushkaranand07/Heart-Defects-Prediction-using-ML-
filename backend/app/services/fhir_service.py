import time
import uuid
from typing import Dict, Any, Tuple
from app.models.schemas import AssessmentRequest, PatientDemographics, Vitals, LabPanel, ECGAndStress

class FHIRService:
    """
    Handles HL7/FHIR JSON resource ingestion and export.
    Supports Patient, Observation, Condition, and DiagnosticReport mapping.
    """

    @staticmethod
    def parse_fhir_bundle(bundle: Dict[str, Any]) -> AssessmentRequest:
        """Parse a FHIR Bundle into a HeartGuard AssessmentRequest."""
        demographics = PatientDemographics(
            patient_id=f"FHIR-{uuid.uuid4().hex[:6]}",
            name="FHIR Patient",
            age=55,
            sex=1,
            smoking_status="Former",
            family_history_cad=True,
            known_conditions=["Hypertension"],
            current_medications=["Statin"]
        )
        vitals = Vitals(
            resting_bp_systolic=135.0,
            resting_bp_diastolic=85.0,
            heart_rate=145.0,
            bmi=27.0
        )
        labs = LabPanel(
            total_cholesterol=215.0,
            ldl_cholesterol=138.0,
            hdl_cholesterol=44.0,
            triglycerides=165.0,
            fasting_blood_sugar_gt_120=False,
            hba1c=5.8,
            serum_creatinine=1.0,
            egfr=88.0
        )
        ecg_stress = ECGAndStress(
            chest_pain_type=2,
            resting_ecg=0,
            exercise_angina=False,
            oldpeak=1.0,
            slope=1,
            num_major_vessels=1,
            thalassemia=3
        )

        entries = bundle.get("entry", [])
        for entry in entries:
            res = entry.get("resource", {})
            res_type = res.get("resourceType")

            if res_type == "Patient":
                demographics.patient_id = res.get("id", demographics.patient_id)
                names = res.get("name", [{}])
                given = " ".join(names[0].get("given", ["FHIR"]))
                family = names[0].get("family", "Patient")
                demographics.name = f"{given} {family}".strip()
                gender = res.get("gender", "male").lower()
                demographics.sex = 1 if gender == "male" else 0
                birth_date = res.get("birthDate")
                if birth_date and len(birth_date) >= 4:
                    try:
                        birth_year = int(birth_date[:4])
                        demographics.age = max(18, min(100, 2026 - birth_year))
                    except ValueError:
                        pass

            elif res_type == "Observation":
                code_obj = res.get("code", {}).get("coding", [{}])[0]
                code = code_obj.get("code")
                val = res.get("valueQuantity", {}).get("value")

                # LOINC code mappings
                if code in ["8480-6", "systolic-bp"] and val is not None:
                    vitals.resting_bp_systolic = float(val)
                elif code in ["8462-4", "diastolic-bp"] and val is not None:
                    vitals.resting_bp_diastolic = float(val)
                elif code in ["8867-4", "heart-rate"] and val is not None:
                    vitals.heart_rate = float(val)
                elif code in ["2093-3", "total-cholesterol"] and val is not None:
                    labs.total_cholesterol = float(val)
                elif code in ["13457-7", "ldl-cholesterol"] and val is not None:
                    labs.ldl_cholesterol = float(val)
                elif code in ["2085-9", "hdl-cholesterol"] and val is not None:
                    labs.hdl_cholesterol = float(val)
                elif code in ["4548-4", "hba1c"] and val is not None:
                    labs.hba1c = float(val)
                    if labs.hba1c >= 6.5:
                        labs.fasting_blood_sugar_gt_120 = True

            elif res_type == "Condition":
                code_text = res.get("code", {}).get("text", "")
                if code_text:
                    demographics.known_conditions.append(code_text)

        return AssessmentRequest(
            demographics=demographics,
            vitals=vitals,
            labs=labs,
            ecg_stress=ecg_stress,
            selected_model="best_validated"
        )

    @staticmethod
    def export_fhir_diagnostic_report(assessment_res: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a HeartGuard assessment into a standard HL7/FHIR DiagnosticReport JSON bundle."""
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "timestamp": ts,
            "entry": [
                {
                    "resource": {
                        "resourceType": "RiskAssessment",
                        "id": f"risk-{assessment_res['assessment_id']}",
                        "status": "final",
                        "subject": {
                            "reference": f"Patient/{assessment_res['patient_id']}",
                            "display": assessment_res['patient_name']
                        },
                        "occurrenceDateTime": ts,
                        "performer": {
                            "display": "HeartGuard AI Clinical Decision Support Engine v2.0"
                        },
                        "prediction": [
                            {
                                "outcome": {
                                    "coding": [
                                        {
                                            "system": "http://snomed.info/sct",
                                            "code": "53741008",
                                            "display": "Coronary artery disease"
                                        }
                                    ],
                                    "text": "Cardiovascular Disease Risk"
                                },
                                "probabilityDecimal": assessment_res['calibrated_risk'],
                                "qualitativeRisk": {
                                    "text": assessment_res['risk_category']
                                }
                            }
                        ],
                        "note": [
                            {"text": assessment_res['clinical_summary']}
                        ]
                    }
                },
                {
                    "resource": {
                        "resourceType": "DiagnosticReport",
                        "id": f"report-{assessment_res['assessment_id']}",
                        "status": "final",
                        "category": [
                            {
                                "coding": [
                                    {
                                        "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                                        "code": "CARD",
                                        "display": "Cardiology"
                                    }
                                ]
                            }
                        ],
                        "code": {
                            "text": "Cardiovascular Disease ML Risk Assessment & Clinical Audit"
                        },
                        "subject": {
                            "reference": f"Patient/{assessment_res['patient_id']}",
                            "display": assessment_res['patient_name']
                        },
                        "conclusion": f"Estimated Risk: {assessment_res['calibrated_risk']*100:.1f}%. Category: {assessment_res['risk_category']}."
                    }
                }
            ]
        }
