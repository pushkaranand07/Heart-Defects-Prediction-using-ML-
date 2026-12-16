from typing import List, Tuple
from app.models.schemas import (
    AssessmentRequest, ClinicalFlag, TriageAction, EvidenceCitation, LabPanel, Vitals, ECGAndStress
)

class ClinicalDecisionEngine:
    """
    Deterministic Clinical Engine for Cardiovascular Triage.
    Encapsulates medical guidelines (AHA/ACC, ESC, JNC-8, ADA, KDIGO).
    Separates medical ground-truth rules from statistical ML inference.
    """

    @staticmethod
    def evaluate_blood_pressure(systolic: float, diastolic: float = 80.0) -> Tuple[str, str, str]:
        """Classify BP according to 2017 AHA/ACC Guidelines."""
        if systolic >= 180 or diastolic >= 120:
            return "HYPERTENSIVE_CRISIS", "Stage 3 Hypertensive Crisis (Imminent End-Organ Risk)", "AHA/ACC 2017 Hypertension Guidelines §6.2"
        elif systolic >= 140 or diastolic >= 90:
            return "STAGE_2_HTN", "Stage 2 Hypertension", "AHA/ACC 2017 Hypertension Guidelines §3.1"
        elif systolic >= 130 or diastolic >= 80:
            return "STAGE_1_HTN", "Stage 1 Hypertension", "AHA/ACC 2017 Hypertension Guidelines §3.1"
        elif systolic >= 120 and systolic < 130 and diastolic < 80:
            return "ELEVATED", "Elevated Blood Pressure", "AHA/ACC 2017 Hypertension Guidelines §3.1"
        else:
            return "NORMAL", "Normal Optimal Blood Pressure", "AHA/ACC 2017 Hypertension Guidelines §3.1"

    @staticmethod
    def evaluate_lipids(labs: LabPanel) -> List[ClinicalFlag]:
        """Classify lipid biomarkers according to NCEP ATP III and 2019 ESC/EAS Dyslipidemia Guidelines."""
        flags = []
        if labs.ldl_cholesterol and labs.ldl_cholesterol >= 190:
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="METABOLIC",
                title="Severe Primary Hypercholesterolemia (LDL ≥ 190 mg/dL)",
                description=f"Patient LDL of {labs.ldl_cholesterol:.0f} mg/dL requires immediate high-intensity statin therapy regardless of baseline ASCVD risk score.",
                guideline_ref="2018 AHA/ACC Cholesterol Guideline §4.2"
            ))
        elif labs.ldl_cholesterol and labs.ldl_cholesterol >= 140:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="METABOLIC",
                title="Elevated Atherogenic LDL Cholesterol",
                description=f"LDL level ({labs.ldl_cholesterol:.0f} mg/dL) exceeds optimal target (< 100 mg/dL for primary prevention, < 55 mg/dL for high-risk CAD).",
                guideline_ref="2019 ESC/EAS Dyslipidemia Guidelines §5.1"
            ))

        if labs.hdl_cholesterol and labs.hdl_cholesterol < 40:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="METABOLIC",
                title="Hypoalphalipoproteinemia (Low Protective HDL)",
                description=f"Serum HDL ({labs.hdl_cholesterol:.0f} mg/dL) is below the cardioprotective threshold (< 40 mg/dL in men, < 50 mg/dL in women).",
                guideline_ref="AHA Scientific Statement on HDL & Atherosclerosis"
            ))

        if labs.triglycerides and labs.triglycerides >= 200:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="METABOLIC",
                title="Hypertriglyceridemia",
                description=f"Triglycerides ({labs.triglycerides:.0f} mg/dL) suggest elevated remnant lipoprotein cholesterol and metabolic syndrome risk.",
                guideline_ref="2018 AHA/ACC Cholesterol Guideline §4.4"
            ))
        return flags

    @staticmethod
    def evaluate_glycemic_renal(labs: LabPanel) -> List[ClinicalFlag]:
        """Classify diabetes and renal biomarkers according to ADA and KDIGO guidelines."""
        flags = []
        if labs.hba1c and labs.hba1c >= 6.5:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="METABOLIC",
                title="Diabetic Glycemic Range (HbA1c ≥ 6.5%)",
                description=f"HbA1c of {labs.hba1c:.1f}% indicates uncontrolled diabetes, conferring a 2-4x independent relative risk multiplier for CAD.",
                guideline_ref="ADA Standards of Medical Care in Diabetes 2024 §10"
            ))
        elif labs.fasting_blood_sugar_gt_120:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="METABOLIC",
                title="Impaired Fasting Glucose (> 120 mg/dL)",
                description="Elevated fasting plasma glucose reflects insulin resistance and systemic vascular endothelial inflammation.",
                guideline_ref="ADA Diagnostic Criteria 2024"
            ))

        if labs.egfr and labs.egfr < 60:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="RENAL",
                title="Chronic Kidney Disease Indicator (eGFR < 60 mL/min/1.73m²)",
                description=f"Renal insufficiency (eGFR {labs.egfr:.0f}) markedly accelerates coronary vascular calcification.",
                guideline_ref="KDIGO 2023 Clinical Practice Guideline for CKD"
            ))
        return flags

    @staticmethod
    def evaluate_ischemic_signs(ecg_stress: ECGAndStress) -> List[ClinicalFlag]:
        """Evaluate electrocardiographic and stress test markers for coronary ischemia."""
        flags = []
        if ecg_stress.oldpeak >= 2.0:
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="ISCHEMIC",
                title="Marked Exercise-Induced ST Depression (Oldpeak ≥ 2.0 mm)",
                description=f"Oldpeak ST depression of {ecg_stress.oldpeak:.1f} mm during stress testing is highly predictive of multi-vessel obstructive CAD.",
                guideline_ref="ACC/AHA Guideline for Exercise Testing §4.1"
            ))
        elif ecg_stress.oldpeak >= 1.0:
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="ISCHEMIC",
                title="Moderate ST Segment Depression",
                description=f"ST depression of {ecg_stress.oldpeak:.1f} mm suggests inducible subendocardial myocardial ischemia under exertion.",
                guideline_ref="ACC/AHA Guideline for Exercise Testing §4.1"
            ))

        if ecg_stress.exercise_angina:
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="ISCHEMIC",
                title="Exercise-Induced Angina Pectoris",
                description="Provocation of angina during physical exertion confirms symptomatic coronary supply/demand mismatch.",
                guideline_ref="2023 AHA/ACC Chronic Coronary Disease Guideline"
            ))

        if ecg_stress.num_major_vessels >= 2:
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="ISCHEMIC",
                title=f"Multi-Vessel Coronary Calcification ({ecg_stress.num_major_vessels} Vessels)",
                description=f"Fluoroscopy demonstrates {ecg_stress.num_major_vessels} major coronary arteries with significant calcific plaque burden.",
                guideline_ref="AHA Consensus Statement on Coronary Artery Calcium"
            ))

        if ecg_stress.thalassemia == 7:  # Reversible defect
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="ISCHEMIC",
                title="Reversible Myocardial Perfusion Defect",
                description="Nuclear SPECT imaging demonstrates viable ischemic myocardium at stress that normalizes at rest, indicating severe flow-limiting stenosis.",
                guideline_ref="ASNC Myocardial Perfusion Imaging Guidelines"
            ))
        return flags

    @classmethod
    def run_full_clinical_audit(cls, req: AssessmentRequest) -> Tuple[List[ClinicalFlag], List[TriageAction], List[EvidenceCitation]]:
        """Synthesize all deterministic clinical rules, generating flags, triage actions, and guideline citations."""
        flags: List[ClinicalFlag] = []

        # 1. Evaluate BP
        bp_code, bp_desc, bp_ref = cls.evaluate_blood_pressure(
            req.vitals.resting_bp_systolic, req.vitals.resting_bp_diastolic or 80.0
        )
        if bp_code == "HYPERTENSIVE_CRISIS":
            flags.append(ClinicalFlag(
                severity="CRITICAL",
                category="HEMODYNAMIC",
                title="Hypertensive Crisis Alert",
                description=f"Resting BP of {req.vitals.resting_bp_systolic:.0f} mm Hg constitutes an immediate clinical emergency.",
                guideline_ref=bp_ref
            ))
        elif bp_code == "STAGE_2_HTN":
            flags.append(ClinicalFlag(
                severity="WARNING",
                category="HEMODYNAMIC",
                title="Stage 2 Hypertension",
                description=f"Resting SBP of {req.vitals.resting_bp_systolic:.0f} mm Hg exceeds target. Recommended dual-agent antihypertensive therapy.",
                guideline_ref=bp_ref
            ))

        # 2. Evaluate Lipids
        flags.extend(cls.evaluate_lipids(req.labs))

        # 3. Evaluate Glycemic / Renal
        flags.extend(cls.evaluate_glycemic_renal(req.labs))

        # 4. Evaluate Ischemic Signs
        flags.extend(cls.evaluate_ischemic_signs(req.ecg_stress))

        # 5. Generate Triage Actions
        triage_actions: List[TriageAction] = []
        has_critical = any(f.severity == "CRITICAL" for f in flags)
        has_warning = any(f.severity == "WARNING" for f in flags)

        if has_critical:
            triage_actions.append(TriageAction(
                priority=1,
                title="Urgent Cardiology Consultation & Workup",
                action_type="DIAGNOSTIC",
                recommendation="Refer patient for expedited comprehensive cardiology evaluation, resting 12-lead ECG, Transthoracic Echocardiogram (TTE), and consideration of Coronary CT Angiography (CCTA) or invasive coronary angiography.",
                evidence_level="Class I, Level A"
            ))
            triage_actions.append(TriageAction(
                priority=2,
                title="Intensive Medical Therapy Initiation",
                action_type="MEDICATION",
                recommendation="Evaluate for guideline-directed medical therapy (GDMT): High-intensity statin (Atorvastatin 40-80mg or Rosuvastatin 20-40mg), ACE-Inhibitor/ARB, and Antiplatelet therapy (Aspirin 81mg) if indicated.",
                evidence_level="Class I, Level A"
            ))
        elif has_warning:
            triage_actions.append(TriageAction(
                priority=1,
                title="Elective Cardiovascular Risk Stratification",
                action_type="DIAGNOSTIC",
                recommendation="Schedule formal outpatient evaluation, non-invasive stress echocardiography or coronary calcium scoring (CAC) to refine long-term risk profile.",
                evidence_level="Class IIa, Level B"
            ))
            triage_actions.append(TriageAction(
                priority=2,
                title="Targeted Risk Factor Modification",
                action_type="LIFESTYLE",
                recommendation="Initiate Mediterranean cardioprotective dietary protocol, aim for systolic BP < 130 mm Hg, LDL-C reduction of ≥ 50%, and target 150 min/wk moderate aerobic exercise.",
                evidence_level="Class I, Level A"
            ))
        else:
            triage_actions.append(TriageAction(
                priority=1,
                title="Primary Prevention & Surveillance",
                action_type="MONITORING",
                recommendation="Maintain routine annual cardiovascular screening, monitor lipid profile and fasting blood glucose every 1-2 years.",
                evidence_level="Class I, Level C"
            ))

        # 6. Guideline Citations
        citations = [
            EvidenceCitation(
                guideline_name="2023 ACC/AHA Chronic Coronary Disease Guideline",
                organization="American College of Cardiology / American Heart Association",
                section="Section 4.1: Evaluation and Management of Suspected CAD",
                recommendation_text="In patients with symptoms or objective signs of myocardial ischemia, prompt risk stratification with clinical evaluation and guideline-directed non-invasive or invasive testing is recommended.",
                evidence_grade="Class I, Level A",
                source_url="https://www.ahajournals.org/doi/10.1161/CIR.0000000000001168"
            ),
            EvidenceCitation(
                guideline_name="2019 ESC Guidelines on Chronic Coronary Syndromes",
                organization="European Society of Cardiology",
                section="Section 5: Diagnostic Approach in Patients with Suspected Angina",
                recommendation_text="Pre-test probability (PTP) and clinical likelihood of CAD should guide the selection of non-invasive diagnostic testing.",
                evidence_grade="Class I, Level B",
                source_url="https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Chronic-Coronary-Syndromes"
            ),
            EvidenceCitation(
                guideline_name="2018 AHA/ACC/AACVPR Cholesterol Clinical Practice Guidelines",
                organization="AHA/ACC Task Force",
                section="Section 4.2: Secondary and Primary Prevention",
                recommendation_text="In patients at high or elevated cardiovascular risk, LDL-C lowering with statin therapy reduces major adverse cardiac events proportionally to absolute LDL reduction.",
                evidence_grade="Class I, Level A",
                source_url="https://www.ahajournals.org/doi/10.1161/CIR.0000000000000625"
            )
        ]

        return flags, triage_actions, citations
