from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class Vitals(BaseModel):
    resting_bp_systolic: float = Field(..., description="Resting Systolic Blood Pressure (mm Hg)", ge=60, le=260)
    resting_bp_diastolic: Optional[float] = Field(80.0, description="Resting Diastolic Blood Pressure (mm Hg)", ge=40, le=160)
    heart_rate: float = Field(..., description="Max Heart Rate achieved or resting HR (bpm)", ge=40, le=240)
    bmi: Optional[float] = Field(26.5, description="Body Mass Index (kg/m^2)", ge=12, le=65)

class LabPanel(BaseModel):
    total_cholesterol: float = Field(..., description="Total Serum Cholesterol (mg/dL)", ge=80, le=700)
    ldl_cholesterol: Optional[float] = Field(130.0, description="LDL Cholesterol (mg/dL)", ge=30, le=400)
    hdl_cholesterol: Optional[float] = Field(45.0, description="HDL Cholesterol (mg/dL)", ge=15, le=120)
    triglycerides: Optional[float] = Field(150.0, description="Triglycerides (mg/dL)", ge=30, le=1000)
    fasting_blood_sugar_gt_120: bool = Field(False, description="Fasting blood sugar > 120 mg/dL")
    hba1c: Optional[float] = Field(5.7, description="HbA1c Glycated Hemoglobin (%)", ge=3.5, le=16.0)
    serum_creatinine: Optional[float] = Field(1.0, description="Serum Creatinine (mg/dL)", ge=0.2, le=12.0)
    egfr: Optional[float] = Field(85.0, description="Estimated Glomerular Filtration Rate (mL/min/1.73m2)", ge=5, le=160)

class ECGAndStress(BaseModel):
    chest_pain_type: int = Field(..., description="1: Typical Angina, 2: Atypical Angina, 3: Non-anginal, 4: Asymptomatic", ge=1, le=4)
    resting_ecg: int = Field(0, description="0: Normal, 1: ST-T wave abnormality, 2: LVH", ge=0, le=2)
    exercise_angina: bool = Field(False, description="Exercise-induced angina present")
    oldpeak: float = Field(0.0, description="ST depression induced by exercise (mm)", ge=0.0, le=8.0)
    slope: int = Field(1, description="1: Upsloping, 2: Flat, 3: Downsloping", ge=1, le=3)
    num_major_vessels: int = Field(0, description="Number of major vessels (0-3) colored by fluoroscopy", ge=0, le=3)
    thalassemia: int = Field(3, description="3: Normal, 6: Fixed defect, 7: Reversible defect", ge=1, le=7)

class PatientDemographics(BaseModel):
    patient_id: Optional[str] = "HG-NEW"
    name: Optional[str] = "Anonymous Patient"
    age: int = Field(..., description="Age in years", ge=18, le=110)
    sex: int = Field(..., description="1: Male, 0: Female", ge=0, le=1)
    smoking_status: Optional[str] = Field("Never", description="Never, Former, Current")
    family_history_cad: Optional[bool] = Field(False, description="First-degree relative with premature CAD")
    known_conditions: Optional[List[str]] = Field(default_factory=list, description="Hypertension, Diabetes, CKD, etc.")
    current_medications: Optional[List[str]] = Field(default_factory=list, description="Statins, ACEi, Beta Blockers")

class AssessmentRequest(BaseModel):
    demographics: PatientDemographics
    vitals: Vitals
    labs: LabPanel
    ecg_stress: ECGAndStress
    selected_model: Optional[str] = "best_validated"  # 'best_validated', 'random_forest', 'xgboost', 'logistic_regression'

class Contributor(BaseModel):
    feature: str
    feature_name: str
    patient_value: Any
    impact_score: float
    direction: str  # 'increases_risk', 'decreases_risk', 'neutral'
    clinical_note: str

class Counterfactual(BaseModel):
    factor: str
    current_value: Any
    target_value: Any
    projected_risk_change_percent: float
    simulated_risk: float
    rationale: str

class ClinicalFlag(BaseModel):
    severity: str  # 'CRITICAL', 'WARNING', 'INFO', 'OPTIMAL'
    category: str  # 'HEMODYNAMIC', 'METABOLIC', 'ISCHEMIC', 'RENAL'
    title: str
    description: str
    guideline_ref: str

class TriageAction(BaseModel):
    priority: int
    title: str
    action_type: str  # 'DIAGNOSTIC', 'MEDICATION', 'LIFESTYLE', 'MONITORING'
    recommendation: str
    evidence_level: str

class EvidenceCitation(BaseModel):
    guideline_name: str
    organization: str
    section: str
    recommendation_text: str
    evidence_grade: str
    source_url: Optional[str] = None

class AssessmentResponse(BaseModel):
    assessment_id: str
    timestamp: str
    patient_id: str
    patient_name: str
    model_used: str
    model_version: str
    raw_probability: float
    calibrated_risk: float
    risk_category: str  # 'LOW', 'MODERATE', 'ELEVATED', 'HIGH', 'CRITICAL'
    confidence_interval: List[float]  # [lower_bound, upper_bound]
    uncertainty_score: float  # 0.0 to 1.0
    is_out_of_distribution: bool
    ood_reason: Optional[str] = None
    top_contributors: List[Contributor]
    counterfactuals: List[Counterfactual]
    clinical_flags: List[ClinicalFlag]
    triage_actions: List[TriageAction]
    evidence_citations: List[EvidenceCitation]
    clinical_summary: str

class PatientSummaryItem(BaseModel):
    id: str
    name: str
    age: int
    sex: str
    last_assessment_date: str
    latest_risk_score: float
    latest_risk_category: str
    active_flags_count: int

class LongitudinalEntry(BaseModel):
    date: str
    risk_score: float
    systolic_bp: float
    ldl_cholesterol: float
    hba1c: float
    notes: str

class PatientFullProfile(BaseModel):
    demographics: PatientDemographics
    vitals: Vitals
    labs: LabPanel
    ecg_stress: ECGAndStress
    longitudinal_history: List[LongitudinalEntry]
    past_assessments: List[Dict[str, Any]]

class ModelMetric(BaseModel):
    model_name: str
    accuracy: float
    roc_auc: float
    pr_auc: float
    sensitivity: float
    specificity: float
    brier_score: float
    is_selected: bool
    description: str

class ModelLaboratoryResponse(BaseModel):
    evaluated_at: str
    dataset_name: str
    total_samples: int
    models: List[ModelMetric]
    calibration_curve: Dict[str, Any]
    feature_importance_ranking: List[Dict[str, Any]]

ModelLaboratoryReport = ModelLaboratoryResponse

class FHIRImportRequest(BaseModel):
    fhir_bundle: Dict[str, Any]

class AuditLogItem(BaseModel):
    log_id: str
    timestamp: str
    patient_id: str
    doctor_name: str
    action: str
    model_version: str
    risk_score: float
    notes: str
