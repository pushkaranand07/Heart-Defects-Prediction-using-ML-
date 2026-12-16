import sqlite3
import json
import uuid
import time
from typing import List, Dict, Any, Optional
from app.core.config import DB_PATH
from app.models.schemas import (
    PatientSummaryItem, PatientFullProfile, PatientDemographics, Vitals, LabPanel, ECGAndStress,
    LongitudinalEntry, AuditLogItem
)

class PatientService:
    _instance = None

    def __init__(self):
        self._init_db()
        self._seed_default_patients()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_conn(self):
        return sqlite3.connect(str(DB_PATH))

    def _init_db(self):
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            sex INTEGER NOT NULL,
            smoking_status TEXT,
            family_history_cad INTEGER,
            known_conditions TEXT,
            current_medications TEXT,
            vitals_json TEXT,
            labs_json TEXT,
            ecg_stress_json TEXT,
            created_at TEXT
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            model_used TEXT NOT NULL,
            model_version TEXT NOT NULL,
            calibrated_risk REAL NOT NULL,
            risk_category TEXT NOT NULL,
            assessment_json TEXT NOT NULL,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS longitudinal_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            record_date TEXT NOT NULL,
            risk_score REAL NOT NULL,
            systolic_bp REAL NOT NULL,
            ldl_cholesterol REAL NOT NULL,
            hba1c REAL NOT NULL,
            notes TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(id)
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            log_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            action TEXT NOT NULL,
            model_version TEXT NOT NULL,
            risk_score REAL NOT NULL,
            notes TEXT
        );
        """)
        conn.commit()
        conn.close()

    def _seed_default_patients(self):
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM patients")
        count = cur.fetchone()[0]
        if count > 0:
            conn.close()
            return

        seed_patients = [
            {
                "id": "HG-00421",
                "name": "Rajesh Kumar",
                "age": 57,
                "sex": 1,
                "smoking_status": "Current",
                "family_history_cad": 1,
                "known_conditions": ["Stage 2 Hypertension", "Type 2 Diabetes", "Dyslipidemia"],
                "current_medications": ["Amlodipine 5mg", "Metformin 500mg"],
                "vitals": {
                    "resting_bp_systolic": 146.0,
                    "resting_bp_diastolic": 92.0,
                    "heart_rate": 134.0,
                    "bmi": 28.4
                },
                "labs": {
                    "total_cholesterol": 242.0,
                    "ldl_cholesterol": 158.0,
                    "hdl_cholesterol": 36.0,
                    "triglycerides": 210.0,
                    "fasting_blood_sugar_gt_120": True,
                    "hba1c": 7.3,
                    "serum_creatinine": 1.2,
                    "egfr": 74.0
                },
                "ecg_stress": {
                    "chest_pain_type": 4,  # Asymptomatic
                    "resting_ecg": 2,      # LVH
                    "exercise_angina": True,
                    "oldpeak": 2.2,
                    "slope": 2,            # Flat
                    "num_major_vessels": 2,
                    "thalassemia": 7       # Reversible defect
                },
                "timeline": [
                    {"date": "2026-02-10", "risk_score": 0.58, "systolic_bp": 138.0, "ldl_cholesterol": 142.0, "hba1c": 6.8, "notes": "Initial routine cardiology screening. Mild chest tightness on exertion."},
                    {"date": "2026-05-18", "risk_score": 0.64, "systolic_bp": 142.0, "ldl_cholesterol": 150.0, "hba1c": 7.0, "notes": "Follow-up visit. Exercise tolerance decreased, medication adherence suboptimal."},
                    {"date": "2026-08-25", "risk_score": 0.74, "systolic_bp": 146.0, "ldl_cholesterol": 158.0, "hba1c": 7.3, "notes": "Recent consultation. Exercise ST depression 2.2mm, referral for angiogram recommended."}
                ]
            },
            {
                "id": "HG-00422",
                "name": "Priya Patel",
                "age": 48,
                "sex": 0,
                "smoking_status": "Never",
                "family_history_cad": 0,
                "known_conditions": ["Mild Hypercholesterolemia"],
                "current_medications": ["Atorvastatin 10mg"],
                "vitals": {
                    "resting_bp_systolic": 118.0,
                    "resting_bp_diastolic": 76.0,
                    "heart_rate": 168.0,
                    "bmi": 23.1
                },
                "labs": {
                    "total_cholesterol": 192.0,
                    "ldl_cholesterol": 105.0,
                    "hdl_cholesterol": 58.0,
                    "triglycerides": 125.0,
                    "fasting_blood_sugar_gt_120": False,
                    "hba1c": 5.4,
                    "serum_creatinine": 0.8,
                    "egfr": 96.0
                },
                "ecg_stress": {
                    "chest_pain_type": 2,  # Atypical Angina
                    "resting_ecg": 0,
                    "exercise_angina": False,
                    "oldpeak": 0.4,
                    "slope": 1,            # Upsloping
                    "num_major_vessels": 0,
                    "thalassemia": 3       # Normal
                },
                "timeline": [
                    {"date": "2026-01-14", "risk_score": 0.18, "systolic_bp": 122.0, "ldl_cholesterol": 120.0, "hba1c": 5.5, "notes": "Baseline executive health check."},
                    {"date": "2026-07-20", "risk_score": 0.14, "systolic_bp": 118.0, "ldl_cholesterol": 105.0, "hba1c": 5.4, "notes": "Annual follow-up. Excellent cardiovascular endurance, no ischemic signs."}
                ]
            },
            {
                "id": "HG-00423",
                "name": "Amit Sharma",
                "age": 63,
                "sex": 1,
                "smoking_status": "Former",
                "family_history_cad": 1,
                "known_conditions": ["Hypertension", "Prior Angina"],
                "current_medications": ["Telmisartan 40mg", "Metoprolol 25mg", "Aspirin 81mg"],
                "vitals": {
                    "resting_bp_systolic": 138.0,
                    "resting_bp_diastolic": 86.0,
                    "heart_rate": 142.0,
                    "bmi": 26.8
                },
                "labs": {
                    "total_cholesterol": 218.0,
                    "ldl_cholesterol": 138.0,
                    "hdl_cholesterol": 42.0,
                    "triglycerides": 178.0,
                    "fasting_blood_sugar_gt_120": False,
                    "hba1c": 5.9,
                    "serum_creatinine": 1.1,
                    "egfr": 82.0
                },
                "ecg_stress": {
                    "chest_pain_type": 3,  # Non-anginal Pain
                    "resting_ecg": 1,      # ST-T wave abnormality
                    "exercise_angina": False,
                    "oldpeak": 1.4,
                    "slope": 2,
                    "num_major_vessels": 1,
                    "thalassemia": 6       # Fixed defect
                },
                "timeline": [
                    {"date": "2026-03-05", "risk_score": 0.44, "systolic_bp": 144.0, "ldl_cholesterol": 152.0, "hba1c": 6.1, "notes": "Post-discharge evaluation."},
                    {"date": "2026-08-10", "risk_score": 0.41, "systolic_bp": 138.0, "ldl_cholesterol": 138.0, "hba1c": 5.9, "notes": "Stable condition on guideline-directed therapy."}
                ]
            }
        ]

        now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        for p in seed_patients:
            cur.execute("""
            INSERT INTO patients (id, name, age, sex, smoking_status, family_history_cad, known_conditions, current_medications, vitals_json, labs_json, ecg_stress_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                p["id"], p["name"], p["age"], p["sex"], p["smoking_status"], p["family_history_cad"],
                json.dumps(p["known_conditions"]), json.dumps(p["current_medications"]),
                json.dumps(p["vitals"]), json.dumps(p["labs"]), json.dumps(p["ecg_stress"]), now
            ))
            for t in p["timeline"]:
                cur.execute("""
                INSERT INTO longitudinal_records (patient_id, record_date, risk_score, systolic_bp, ldl_cholesterol, hba1c, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (p["id"], t["date"], t["risk_score"], t["systolic_bp"], t["ldl_cholesterol"], t["hba1c"], t["notes"]))

        conn.commit()
        conn.close()

    def list_patients(self) -> List[PatientSummaryItem]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT id, name, age, sex FROM patients ORDER BY name ASC")
        rows = cur.fetchall()
        summary_list = []
        for r in rows:
            pid, name, age, sex_code = r
            # Get latest longitudinal record
            cur.execute("SELECT record_date, risk_score FROM longitudinal_records WHERE patient_id = ? ORDER BY record_date DESC LIMIT 1", (pid,))
            lr = cur.fetchone()
            last_date = lr[0] if lr else "2026-08-25"
            risk = lr[1] if lr else 0.50

            cat = "HIGH" if risk >= 0.60 else ("ELEVATED" if risk >= 0.40 else "LOW")

            summary_list.append(PatientSummaryItem(
                id=pid,
                name=name,
                age=age,
                sex="Male" if sex_code == 1 else "Female",
                last_assessment_date=last_date,
                latest_risk_score=round(risk, 3),
                latest_risk_category=cat,
                active_flags_count=3 if risk >= 0.60 else (1 if risk >= 0.40 else 0)
            ))
        conn.close()
        return summary_list

    def get_patient_profile(self, patient_id: str) -> Optional[PatientFullProfile]:
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
        SELECT id, name, age, sex, smoking_status, family_history_cad, known_conditions, current_medications, vitals_json, labs_json, ecg_stress_json
        FROM patients WHERE id = ?
        """, (patient_id,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return None

        (pid, name, age, sex, smoking, fam_cad, known_cond, meds, vitals_raw, labs_raw, ecg_raw) = row

        demographics = PatientDemographics(
            patient_id=pid,
            name=name,
            age=age,
            sex=sex,
            smoking_status=smoking,
            family_history_cad=bool(fam_cad),
            known_conditions=json.loads(known_cond or "[]"),
            current_medications=json.loads(meds or "[]")
        )
        vitals = Vitals(**json.loads(vitals_raw))
        labs = LabPanel(**json.loads(labs_raw))
        ecg_stress = ECGAndStress(**json.loads(ecg_raw))

        cur.execute("SELECT record_date, risk_score, systolic_bp, ldl_cholesterol, hba1c, notes FROM longitudinal_records WHERE patient_id = ? ORDER BY record_date ASC", (patient_id,))
        time_rows = cur.fetchall()
        timeline = [
            LongitudinalEntry(
                date=tr[0], risk_score=tr[1], systolic_bp=tr[2],
                ldl_cholesterol=tr[3], hba1c=tr[4], notes=tr[5]
            ) for tr in time_rows
        ]

        cur.execute("SELECT id, timestamp, model_used, calibrated_risk, risk_category, assessment_json FROM assessments WHERE patient_id = ? ORDER BY timestamp DESC", (patient_id,))
        past_assessments = [
            {
                "id": ar[0], "timestamp": ar[1], "model_used": ar[2],
                "calibrated_risk": ar[3], "risk_category": ar[4],
                "details": json.loads(ar[5])
            } for ar in cur.fetchall()
        ]

        conn.close()
        return PatientFullProfile(
            demographics=demographics,
            vitals=vitals,
            labs=labs,
            ecg_stress=ecg_stress,
            longitudinal_history=timeline,
            past_assessments=past_assessments
        )

    def save_assessment_record(self, assessment_data: Dict[str, Any], doctor_name: str = "Dr. Sharma") -> str:
        conn = self._get_conn()
        cur = conn.cursor()
        aid = assessment_data.get("assessment_id", f"HG-AS-{uuid.uuid4().hex[:8]}")
        pid = assessment_data.get("patient_id", "HG-00421")
        ts = assessment_data.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))

        cur.execute("""
        INSERT OR REPLACE INTO assessments (id, patient_id, timestamp, model_used, model_version, calibrated_risk, risk_category, assessment_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            aid, pid, ts, assessment_data.get("model_used", "Random Forest"),
            assessment_data.get("model_version", "v2.1"),
            assessment_data.get("calibrated_risk", 0.5),
            assessment_data.get("risk_category", "ELEVATED"),
            json.dumps(assessment_data)
        ))

        # Add longitudinal entry
        cur.execute("""
        INSERT INTO longitudinal_records (patient_id, record_date, risk_score, systolic_bp, ldl_cholesterol, hba1c, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            pid, time.strftime("%Y-%m-%d"),
            assessment_data.get("calibrated_risk", 0.5),
            145.0, 150.0, 7.0, "Clinical AI evaluation recorded by " + doctor_name
        ))

        # Add audit log
        cur.execute("""
        INSERT INTO audit_logs (log_id, timestamp, patient_id, doctor_name, action, model_version, risk_score, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            f"LOG-{uuid.uuid4().hex[:8]}", ts, pid, doctor_name, "CARDIOVASCULAR_ASSESSMENT_COMPLETED",
            assessment_data.get("model_version", "v2.1"),
            assessment_data.get("calibrated_risk", 0.5),
            "Assessment reviewed and logged into clinical decision support history."
        ))

        conn.commit()
        conn.close()
        return aid
