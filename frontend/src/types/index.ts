export interface Vitals {
  resting_bp_systolic: number;
  resting_bp_diastolic?: number;
  heart_rate: number;
  bmi?: number;
}

export interface LabPanel {
  total_cholesterol: number;
  ldl_cholesterol?: number;
  hdl_cholesterol?: number;
  triglycerides?: number;
  fasting_blood_sugar_gt_120: boolean;
  hba1c?: number;
  serum_creatinine?: number;
  egfr?: number;
}

export interface ECGAndStress {
  chest_pain_type: number; // 1: Typical, 2: Atypical, 3: Non-anginal, 4: Asymptomatic
  resting_ecg: number; // 0: Normal, 1: ST-T, 2: LVH
  exercise_angina: boolean;
  oldpeak: number;
  slope: number; // 1: Upsloping, 2: Flat, 3: Downsloping
  num_major_vessels: number;
  thalassemia: number; // 3: Normal, 6: Fixed, 7: Reversible
}

export interface PatientDemographics {
  patient_id?: string;
  name?: string;
  age: number;
  sex: number; // 1: Male, 0: Female
  smoking_status?: string;
  family_history_cad?: boolean;
  known_conditions?: string[];
  current_medications?: string[];
}

export interface AssessmentRequest {
  demographics: PatientDemographics;
  vitals: Vitals;
  labs: LabPanel;
  ecg_stress: ECGAndStress;
  selected_model?: string;
}

export interface Contributor {
  feature: string;
  feature_name: string;
  patient_value: any;
  impact_score: number;
  direction: 'increases_risk' | 'decreases_risk' | 'neutral';
  clinical_note: string;
}

export interface Counterfactual {
  factor: string;
  current_value: any;
  target_value: any;
  projected_risk_change_percent: number;
  simulated_risk: number;
  rationale: string;
}

export interface ClinicalFlag {
  severity: 'CRITICAL' | 'WARNING' | 'INFO' | 'OPTIMAL';
  category: 'HEMODYNAMIC' | 'METABOLIC' | 'ISCHEMIC' | 'RENAL';
  title: string;
  description: string;
  guideline_ref: string;
}

export interface TriageAction {
  priority: number;
  title: string;
  action_type: 'DIAGNOSTIC' | 'MEDICATION' | 'LIFESTYLE' | 'MONITORING';
  recommendation: string;
  evidence_level: string;
}

export interface EvidenceCitation {
  guideline_name: string;
  organization: string;
  section: string;
  recommendation_text: string;
  evidence_grade: string;
  source_url?: string;
}

export interface AssessmentResponse {
  assessment_id: string;
  timestamp: string;
  patient_id: string;
  patient_name: string;
  model_used: string;
  model_version: string;
  raw_probability: number;
  calibrated_risk: number;
  risk_category: 'LOW' | 'MODERATE' | 'ELEVATED' | 'HIGH' | 'CRITICAL';
  confidence_interval: [number, number];
  uncertainty_score: number;
  is_out_of_distribution: boolean;
  ood_reason?: string;
  top_contributors: Contributor[];
  counterfactuals: Counterfactual[];
  clinical_flags: ClinicalFlag[];
  triage_actions: TriageAction[];
  evidence_citations: EvidenceCitation[];
  clinical_summary: string;
}

export interface PatientSummaryItem {
  id: string;
  name: string;
  age: number;
  sex: string;
  last_assessment_date: string;
  latest_risk_score: number;
  latest_risk_category: string;
  active_flags_count: number;
}

export interface LongitudinalEntry {
  date: string;
  risk_score: number;
  systolic_bp: number;
  ldl_cholesterol: number;
  hba1c: number;
  notes: string;
}

export interface PatientFullProfile {
  demographics: PatientDemographics;
  vitals: Vitals;
  labs: LabPanel;
  ecg_stress: ECGAndStress;
  longitudinal_history: LongitudinalEntry[];
  past_assessments: any[];
}

export interface ModelMetric {
  model_name: string;
  accuracy: number;
  roc_auc: number;
  pr_auc: number;
  sensitivity: number;
  specificity: number;
  brier_score: number;
  is_selected: boolean;
  description: string;
}

export interface ModelLaboratoryReport {
  evaluated_at: string;
  dataset_name: string;
  total_samples: number;
  models: ModelMetric[];
  calibration_curve: {
    predicted_probabilities: number[];
    observed_fractions: number[];
  };
  feature_importance_ranking: {
    feature: string;
    name: string;
    importance: number;
  }[];
}
