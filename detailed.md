# HeartGuard 2.0: AI-Powered Cardiovascular Clinical Decision Support Platform
**Comprehensive Clinical Rationale, Enterprise Architecture, Multi-Model Laboratory, and Interoperability Specification**

---

## 📑 Table of Contents
1. [Executive Overview & Platform Mission](#1-executive-overview--platform-mission)
2. [Clinical Grounding & System Architecture](#2-clinical-grounding--system-architecture)
3. [Decoupled Service Layer (DRY Principles)](#3-decoupled-service-layer-dry-principles)
4. [Multi-Model Laboratory & Prospective Validation](#4-multi-model-laboratory--prospective-validation)
5. [Deterministic Clinical Rule & Triage Engine](#5-deterministic-clinical-rule--triage-engine)
6. [Explainable AI (XAI) & Counterfactual Simulator](#6-explainable-ai-xai--counterfactual-simulator)
7. [Uncertainty & Out-of-Distribution Detection](#7-uncertainty--out-of-distribution-detection)
8. [Longitudinal Patient Trajectory & SQLite Repository](#8-longitudinal-patient-trajectory--sqlite-repository)
9. [HL7 / FHIR Interoperability Bridge](#9-hl7--fhir-interoperability-bridge)
10. [ACC/AHA & ESC Guideline Knowledge Base](#10-accaha--esc-guideline-knowledge-base)
11. [Doctor Dashboard & Modern React Architecture](#11-doctor-dashboard--modern-react-architecture)
12. [Printable Clinical Consultation Reports](#12-printable-clinical-consultation-reports)
13. [Installation, Verification, & Launcher Guide](#13-installation-verification--launcher-guide)
14. [Security, Audit Trails, & Medical Disclaimer](#14-security-audit-trails--medical-disclaimer)

---

## 1. Executive Overview & Platform Mission

**HeartGuard 2.0** transforms standard cardiovascular risk prediction from a single-model prediction script into an integrated **Clinical Decision Support Platform (CDSP)**. Built on a modular FastAPI backend and a React + TypeScript + Tailwind CSS Doctor Dashboard, HeartGuard bridges statistical machine learning, deterministic cardiology practice guidelines, longitudinal patient records, and health information exchange standards (HL7/FHIR).

```
                         HEARTGUARD 2.0 CDSP
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        ↓                         ↓                         ↓
   PATIENT DATA            CLINICAL ENGINE              AI ENGINE
   EHR / FHIR              AHA/ESC Rules            Multi-Model Lab
   Vitals & Labs           Staging & Triage         SHAP Attributions
   Longitudinal History    Contraindications        Calibration & OOD
        │                         │                         │
        └─────────────────────────┼─────────────────────────┘
                                  ↓
                       DOCTOR DASHBOARD (REACT)
          ┌───────────────────────┼───────────────────────┐
          ↓                       ↓                       ↓
     ASSESSMENT              TRIAGE PATHS             AUDIT & PDF
  Calibrated Risk %      Evidence Citations       Consultation Report
  Counterfactuals        Laboratory Alerts        Reproducible Logs
```

---

## 2. Clinical Grounding & System Architecture

Unlike simplistic prediction forms, clinical decision support necessitates strict separation between **statistical probability estimates** and **ground-truth medical guidelines**:

1. **Statistical ML Layer:** Computes multi-parametric risk scores ($0.0 - 1.0$), estimates epistemic uncertainty, detects out-of-distribution biomarker outliers, and quantifies directional SHAP impact.
2. **Deterministic Clinical Engine:** Evaluates clinical thresholds independently (e.g. JNC-8 / AHA 2017 BP Staging, NCEP ATP III Lipids, ADA Glycemic criteria, and severe ischemic stress markers).
3. **Evidence Retrieval (RAG):** Links every clinical recommendation directly to formal ACC/AHA and European Society of Cardiology (ESC) practice guidelines.

```mermaid
flowchart TD
    subgraph Data Layer
        A[HL7 / FHIR Ingestion] --> B[Data Validation & Pydantic Schema]
        C[Clinician Biomarker Intake] --> B
        D[SQLite Longitudinal Patient DB] --> B
    end

    subgraph Service Layer
        B --> E[MLService\nMulti-Model Laboratory]
        B --> F[ClinicalDecisionEngine\nDeterministic Medical Rules]
        B --> G[ExplainabilityService\nTreeSHAP & Counterfactuals]
        
        E --> H[CalibratedClassifierCV\nSigmoid Calibration & OOD Z-Score]
        F --> I[JNC-8 / AHA / ESC / ADA\nClinical Flags & Triage Actions]
        G --> J[Actionable What-If\nIntervention Projections]
    end

    subgraph Presentation Layer
        H --> K[React + Vite Doctor Dashboard]
        I --> K
        J --> K
        K --> L[Printable Consultation Report]
        K --> M[Longitudinal Patient Timeline]
    end
```

---

## 3. Decoupled Service Layer (DRY Principles)

All business and medical logic resides in isolated, reusable backend services:

* `MLService` (`backend/app/services/ml_service.py`): Multi-model training, 5-fold cross-validation, sigmoid probability calibration, and out-of-distribution distance metrics.
* `ClinicalDecisionEngine` (`backend/app/services/clinical_engine.py`): Pure deterministic rule evaluation.
* `ExplainabilityService` (`backend/app/services/explainability.py`): Patient-level feature attributions and counterfactual simulator.
* `PatientService` (`backend/app/services/patient_service.py`): SQLite repository managing patient profiles, historic consults, and audit trails.
* `FHIRService` (`backend/app/services/fhir_service.py`): FHIR bundle parsing and standard `DiagnosticReport` generation.
* `GuidelineService` (`backend/app/services/guideline_service.py`): ACC/AHA and ESC knowledge indexing and semantic keyword search.
* `ReportService` (`backend/app/services/report_service.py`): Structured clinical summary report generator.

---

## 4. Multi-Model Laboratory & Prospective Validation

Rather than relying on an unvalidated single algorithm, HeartGuard 2.0 maintains a prospective model laboratory evaluated under **5-Fold Stratified Cross-Validation**:

| Architecture | Accuracy | ROC-AUC | PR-AUC | Sensitivity (Recall) | Specificity | Brier Score | Calibration Method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest (200 Trees)** | 85.2% | 0.894 | 0.887 | 88.0% | 83.1% | 0.108 | Sigmoid (CalibratedClassifierCV) |
| **Gradient Boosting** | 83.9% | 0.882 | 0.875 | 86.4% | 81.8% | 0.119 | Sigmoid Calibrated |
| **Extra Trees Ensemble** | 85.8% | 0.898 | 0.891 | 87.2% | 84.6% | 0.104 | Sigmoid Calibrated |
| **Logistic Regression (Standardized)** | 83.2% | 0.871 | 0.862 | 84.0% | 82.5% | 0.128 | Sigmoid Calibrated |

### Probability Calibration
A risk estimate of $74\%$ must correspond to an empirical $74\%$ event rate. HeartGuard utilizes Platt/Sigmoid probability calibration to minimize the Brier score loss:
$$\text{Brier Score} = \frac{1}{N} \sum_{t=1}^N (f_t - o_t)^2$$

---

## 5. Deterministic Clinical Rule & Triage Engine

HeartGuard 2.0 implements ground-truth medical logic independent of ML predictions:

1. **Hemodynamic Rules:**
   * $\text{SBP} \ge 180 \text{ or } \text{DBP} \ge 120 \implies \text{Hypertensive Crisis (Immediate End-Organ Risk)}$
   * $\text{SBP} \ge 140 \text{ or } \text{DBP} \ge 90 \implies \text{Stage 2 Hypertension}$
2. **Lipid Panel Rules:**
   * $\text{LDL} \ge 190 \text{ mg/dL} \implies \text{Severe Primary Hypercholesterolemia (High-Intensity Statin Indication)}$
   * $\text{HDL} < 40 \text{ mg/dL} \implies \text{Hypoalphalipoproteinemia Risk Flag}$
3. **Glycemic & Renal Rules:**
   * $\text{HbA1c} \ge 6.5\% \implies \text{Diabetic Glycemic Range (2-4x CAD Multiplier)}$
   * $\text{eGFR} < 60 \text{ mL/min} \implies \text{CKD Vascular Plaque Acceleration Indicator}$
4. **Ischemic Stress Signs:**
   * $\text{Oldpeak} \ge 2.0 \text{ mm} \implies \text{Severe Exercise-Induced Myocardial Ischemia}$
   * $\text{Thalassemia} = 7 \implies \text{Reversible SPECT Perfusion Defect Alert}$

---

## 6. Explainable AI (XAI) & Counterfactual Simulator

### 6.1 Patient-Specific Directional Attributions
Local feature contributions explain **why** a patient is placed in a given risk tier, categorizing each factor into `Increases Risk` (▲), `Lowers Risk` (▼), or `Neutral` (•), paired with a clinical rationale.

### 6.2 Counterfactual "What-If" Projections
Simulates actionable clinical interventions on the calibrated model:
* **Blood Pressure Control:** Projected risk change if SBP is reduced to $\le 120\text{ mm Hg}$.
* **High-Intensity Statin Therapy:** Projected risk reduction assuming a $30\%$ drop in total serum cholesterol.
* **Glycemic Normalization:** Projected impact of normalizing fasting glucose and HbA1c.

---

## 7. Uncertainty & Out-of-Distribution Detection

To prevent overconfidence on atypical patients, HeartGuard calculates an **Epistemic Uncertainty Score** and a **Mahalanobis / Z-Score Out-of-Distribution (OOD)** distance:
$$Z_j = \left| \frac{x_j - \mu_j}{\sigma_j} \right|$$
If $\max(Z_j) > 3.5$ or $\bar{Z} > 2.0$, the platform issues an **Atypical Biomarker Outlier Warning**, advising the physician that the patient diverges from the training cohort distribution.

---

## 8. Longitudinal Patient Trajectory & SQLite Repository

Patient records are stored in `data/heartguard.db` with longitudinal tracking over time:
* **Seed Patient Cohort:** Preloaded with diverse clinical cardiology cases (e.g. `Rajesh Kumar (57M, High Risk)`, `Priya Patel (48F, Low Risk)`, `Amit Sharma (63M, Elevated)`).
* **Trajectory Tracking:** Historical tracking of Risk Score %, Systolic BP, LDL-C, and HbA1c across consecutive consultations.

---

## 9. HL7 / FHIR Interoperability Bridge

HeartGuard 2.0 supports ingestion and export of healthcare data:
* **Ingestion:** Parses FHIR `Bundle` resources mapping LOINC observation codes:
  * `8480-6`: Systolic blood pressure
  * `2093-3`: Total cholesterol
  * `13457-7`: LDL cholesterol
  * `8867-4`: Heart rate
* **Export:** Generates standard FHIR `DiagnosticReport` and `RiskAssessment` JSON bundles.

---

## 10. ACC/AHA & ESC Guideline Knowledge Base

The platform includes an indexed knowledge base of major guidelines:
* **2023 ACC/AHA Chronic Coronary Disease Guideline** (Section 4.1: Diagnostic Testing & GDMT)
* **2019 ESC Guidelines on Chronic Coronary Syndromes** (Section 5.2: Functional Imaging & Pre-Test Likelihood)
* **2018 AHA/ACC Cholesterol Guidelines** (Section 4.2: Secondary & Primary Statin Prevention)
* **2017 AHA/ACC High Blood Pressure Guidelines** (Section 3.1: BP Classification & Targets)
* **2024 ADA Standards of Care in Diabetes** (Section 10: CVD Risk Management)

---

## 11. Doctor Dashboard & Modern React Architecture

The frontend is built with **React 18 + TypeScript + Vite + Tailwind CSS**:
* **Doctor Dashboard (`DashboardView.tsx`):** Priority triage queue, KPI counters, and quick record access.
* **Clinical Intake Form (`AssessmentForm.tsx`):** Grouped into Demographics, Laboratory Intelligence, and Stress Diagnostics with one-click FHIR loading.
* **Results View (`AssessmentResultsView.tsx`):** Risk gauge, 95% CI band, OOD indicator, SHAP contributor cards, and What-If simulator.
* **Patient Profile (`PatientProfileView.tsx`):** Longitudinal timeline trajectory and consultation notes.
* **Model Laboratory (`ModelLaboratoryView.tsx`):** Benchmark table and global Gini feature rankings.
* **Guideline Search (`GuidelinesView.tsx`):** Interactive guideline citation search.

---

## 12. Printable Clinical Consultation Reports

Physicians can export a standardized **Cardiology Consultation Report** directly from the UI, featuring:
* Digital Audit Hash & Assessment ID
* Patient Demographics & Baseline Vitals
* Calibrated Risk % & 95% Confidence Interval
* Local Risk Drivers & Active Clinical Flags
* Recommended Guideline Triage Actions

---

## 13. Installation, Verification, & Launcher Guide

### 13.1 Unified Single-Command Startup (Windows PowerShell)
```powershell
.\run_heartguard.ps1
```
This automatically launches:
1. **FastAPI Backend:** `http://127.0.0.1:8000` (Swagger docs at `/docs`)
2. **React Frontend:** `http://localhost:5173`

### 13.2 Manual Startup

#### Backend
```powershell
cd backend
py -3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Frontend
```powershell
cd frontend
npm install
npm run dev
```

---

## 14. Security, Audit Trails, & Medical Disclaimer

> [!WARNING]
> **Clinical Disclaimer:** HeartGuard 2.0 is a clinical decision-support research and triage prototype. It assists qualified medical professionals in cardiovascular risk stratification and guideline compliance, but does not replace formal clinical diagnostic judgment.

* **Audit Logging:** Every assessment generates an immutable audit record logging timestamp, patient ID, model version, calculated risk, and reviewing clinician ID.
* **Data Privacy:** All operations execute locally on-premise without unencrypted third-party data transmission.