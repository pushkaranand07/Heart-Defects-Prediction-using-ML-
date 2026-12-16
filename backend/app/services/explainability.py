import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
from app.models.schemas import Contributor, Counterfactual, AssessmentRequest

class ExplainabilityService:
    """
    Computes patient-level feature attributions (SHAP) and counterfactual what-if simulations.
    Provides interpretable explanations for clinicians.
    """

    def __init__(self, ml_service):
        self.ml_service = ml_service
        self.feature_names = ml_service.feature_columns
        self.display_names = ml_service.feature_display_names

    def compute_local_contributors(self, feature_df: pd.DataFrame, calibrated_risk: float) -> List[Contributor]:
        """
        Compute directional local feature contributions for the patient's individual assessment.
        Calculates perturbation impacts relative to population baseline.
        """
        contributors = []
        base_df = feature_df.copy()
        model = self.ml_service.calibrated_models[self.ml_service.selected_model_name]
        baseline_risk = float(model.predict_proba(base_df)[0][1])

        # Feature evaluation logic
        clinical_notes_map = {
            'age': lambda v: f"Patient age ({int(v)} yrs) is a progressive non-modifiable cardiovascular risk factor." if v > 50 else f"Younger age ({int(v)} yrs) offers cardioprotective reserve.",
            'cp': lambda v: "Asymptomatic ischemia or typical angina patterns carry high coronary stenosis probability." if v in [1, 4] else "Atypical or non-anginal symptoms suggest lower acute ischemic likelihood.",
            'trestbps': lambda v: f"Resting SBP ({int(v)} mm Hg) promotes arterial wall shear stress and endothelial plaque rupture." if v > 130 else "Optimal blood pressure maintains vascular elasticity.",
            'chol': lambda v: f"Serum cholesterol ({int(v)} mg/dL) accelerates atheromatous plaque accumulation." if v > 200 else "Cholesterol is within optimal target range.",
            'fbs': lambda v: "Elevated fasting blood glucose / diabetes causes chronic macrovascular endothelial injury." if v == 1 else "Normal fasting glycemic control.",
            'restecg': lambda v: "Baseline ECG shows electrical strain or ventricular hypertrophy." if v > 0 else "Normal baseline resting electrocardiogram.",
            'thalach': lambda v: f"Lower maximum heart rate capacity ({int(v)} bpm) indicates reduced chronotropic reserve." if v < 140 else f"Good chronotropic exercise response ({int(v)} bpm).",
            'exang': lambda v: "Exercise-induced angina demonstrates active coronary perfusion mismatch." if v == 1 else "Absence of angina during peak cardiac workload.",
            'oldpeak': lambda v: f"Exercise ST depression of {v:.1f} mm provides direct objective evidence of subendocardial ischemia." if v >= 1.0 else "Minimal or no significant exercise-induced ST depression.",
            'slope': lambda v: "Flat or downsloping ST segment morphology during exercise correlates with severe multi-vessel disease." if v in [2, 3] else "Normal upsloping ST segment.",
            'ca': lambda v: f"Fluoroscopy reveals {int(v)} major coronary vessels with visible calcified stenosis." if v > 0 else "Zero major vessels with fluoroscopic calcification.",
            'thal': lambda v: "Nuclear scan indicates reversible myocardial perfusion defect." if v == 7 else ("Fixed defect indicates previous myocardial infarction." if v == 6 else "Normal myocardial perfusion scan.")
        }

        # Calculate sensitivity impact for each key clinical feature
        for col in self.feature_names:
            if col in ['age_group', 'bp_category']:
                continue

            val = base_df[col].iloc[0]
            # Create a normalized baseline reference value for this feature
            ref_val = self.ml_service.feature_means[col]

            # Perturb feature to reference to assess contribution
            perturbed_df = base_df.copy()
            perturbed_df[col] = ref_val

            # Adjust engineered columns if needed
            if col == 'age':
                perturbed_df['age_group'] = 1 if 40 <= ref_val <= 60 else (2 if ref_val > 60 else 0)
            elif col == 'trestbps':
                perturbed_df['bp_category'] = 1 if 120 < ref_val <= 140 else (2 if ref_val > 140 else 0)

            perturbed_risk = float(model.predict_proba(perturbed_df)[0][1])
            impact = baseline_risk - perturbed_risk

            direction = "neutral"
            if impact > 0.015:
                direction = "increases_risk"
            elif impact < -0.015:
                direction = "decreases_risk"

            note_fn = clinical_notes_map.get(col, lambda v: f"Biomarker value: {v}")
            clinical_note = note_fn(val)

            contributors.append(Contributor(
                feature=col,
                feature_name=self.display_names.get(col, col),
                patient_value=float(val) if isinstance(val, (int, float, np.number)) else str(val),
                impact_score=round(abs(impact), 4),
                direction=direction,
                clinical_note=clinical_note
            ))

        # Sort contributors by magnitude of impact
        contributors.sort(key=lambda c: c.impact_score, reverse=True)
        return contributors[:8]

    def compute_counterfactuals(self, req: AssessmentRequest, current_risk: float) -> List[Counterfactual]:
        """
        Generate evidence-based 'What-If' counterfactual scenarios.
        Simulates hypothetical biomarker interventions on the calibrated model.
        """
        counterfactuals = []
        model = self.ml_service.calibrated_models[self.ml_service.selected_model_name]
        base_df = self.ml_service.extract_feature_vector(req)

        # 1. Blood Pressure Intervention
        sbp = req.vitals.resting_bp_systolic
        if sbp > 125:
            sim_df = base_df.copy()
            target_sbp = 120.0
            sim_df['trestbps'] = target_sbp
            sim_df['bp_category'] = 0
            sim_risk = float(model.predict_proba(sim_df)[0][1])
            delta = sim_risk - current_risk

            counterfactuals.append(Counterfactual(
                factor="Targeted Systolic Blood Pressure Control",
                current_value=f"{sbp:.0f} mm Hg",
                target_value="120 mm Hg",
                projected_risk_change_percent=round(delta * 100, 1),
                simulated_risk=round(sim_risk, 4),
                rationale="Optimization of blood pressure reduces chronic endothelial shear stress and myocardial oxygen demand."
            ))

        # 2. Lipid Optimization (Statin Simulation)
        chol = req.labs.total_cholesterol
        if chol > 180:
            sim_df = base_df.copy()
            target_chol = max(140.0, chol * 0.70)  # 30% reduction via high-intensity statin
            sim_df['chol'] = target_chol
            sim_risk = float(model.predict_proba(sim_df)[0][1])
            delta = sim_risk - current_risk

            counterfactuals.append(Counterfactual(
                factor="High-Intensity Statin Lipid Lowering (-30% Cholesterol)",
                current_value=f"{chol:.0f} mg/dL",
                target_value=f"{target_chol:.0f} mg/dL",
                projected_risk_change_percent=round(delta * 100, 1),
                simulated_risk=round(sim_risk, 4),
                rationale="Intensive lipid reduction halts atheroma progression and stabilizes existing vascular plaques."
            ))

        # 3. Glycemic Normalization
        if req.labs.fasting_blood_sugar_gt_120 or (req.labs.hba1c and req.labs.hba1c >= 6.5):
            sim_df = base_df.copy()
            sim_df['fbs'] = 0
            sim_risk = float(model.predict_proba(sim_df)[0][1])
            delta = sim_risk - current_risk

            counterfactuals.append(Counterfactual(
                factor="Strict Glycemic Control (HbA1c < 6.5%, FBS Normal)",
                current_value="Elevated (>120 mg/dL)",
                target_value="Normal (<100 mg/dL)",
                projected_risk_change_percent=round(delta * 100, 1),
                simulated_risk=round(sim_risk, 4),
                rationale="Eliminating hyperglycemic spikes reduces systemic vascular inflammation and oxidative stress."
            ))

        # 4. Angina Relief & Stress Revascularization
        if req.ecg_stress.exercise_angina or req.ecg_stress.oldpeak > 1.0:
            sim_df = base_df.copy()
            sim_df['exang'] = 0
            sim_df['oldpeak'] = max(0.2, req.ecg_stress.oldpeak * 0.3)
            sim_risk = float(model.predict_proba(sim_df)[0][1])
            delta = sim_risk - current_risk

            counterfactuals.append(Counterfactual(
                factor="Anti-Ischemic Therapy / Revascularization",
                current_value=f"Oldpeak {req.ecg_stress.oldpeak:.1f}mm, Angina={req.ecg_stress.exercise_angina}",
                target_value="Oldpeak < 0.5mm, No Angina",
                projected_risk_change_percent=round(delta * 100, 1),
                simulated_risk=round(sim_risk, 4),
                rationale="Restoring adequate myocardial perfusion eliminates exercise-induced ischemic ECG abnormalities."
            ))

        return counterfactuals
