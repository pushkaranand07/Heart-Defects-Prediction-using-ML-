from typing import List, Dict, Any
from app.models.schemas import EvidenceCitation

class GuidelineService:
    """
    RAG & Knowledge Service for ACC/AHA, ESC, and ADA Cardiovascular Clinical Guidelines.
    Allows clinicians to query evidence and verify recommendations.
    """

    GUIDELINES_DB = [
        {
            "id": "AHA-2023-CCD",
            "title": "2023 ACC/AHA Guideline for the Management of Patients With Chronic Coronary Disease",
            "organization": "AHA / ACC Joint Committee",
            "topics": ["angina", "st depression", "ischemia", "statin", "aspirin", "revascularization", "beta blocker"],
            "section": "Section 4.1: Diagnostic Testing and Symptom Evaluation",
            "recommendation": "In patients with stable symptoms suspected of coronary disease, stress testing (with imaging if baseline ECG abnormal) or coronary computed tomography angiography (CCTA) is indicated for anatomical and functional diagnosis.",
            "evidence_grade": "Class I, Level A",
            "year": 2023,
            "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001168"
        },
        {
            "id": "ESC-2019-CCS",
            "title": "2019 ESC Guidelines for the Diagnosis and Management of Chronic Coronary Syndromes",
            "organization": "European Society of Cardiology",
            "topics": ["pre-test probability", "chest pain", "ecg", "perfusion", "thalassemia", "exercise stress"],
            "section": "Section 5.2: Non-invasive Functional Imaging",
            "recommendation": "Functional imaging for myocardial ischemia (stress echocardiography, SPECT, or stress CMR) is recommended when CAD likelihood is high or when resting ECG precludes reliable ST-segment analysis.",
            "evidence_grade": "Class I, Level B",
            "year": 2019,
            "url": "https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Chronic-Coronary-Syndromes"
        },
        {
            "id": "AHA-2018-CHOL",
            "title": "2018 AHA/ACC/AACVPR Guideline on the Management of Blood Cholesterol",
            "organization": "AHA / ACC Task Force",
            "topics": ["cholesterol", "ldl", "triglycerides", "statin", "ezetimibe", "atherosclerosis"],
            "section": "Section 4.2: Secondary Prevention in Clinical ASCVD",
            "recommendation": "High-intensity statin therapy (Atorvastatin 80mg or Rosuvastatin 20-40mg) is recommended to achieve a ≥50% reduction in LDL-C levels in patients with elevated cardiovascular risk.",
            "evidence_grade": "Class I, Level A",
            "year": 2018,
            "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000000625"
        },
        {
            "id": "AHA-2017-HTN",
            "title": "2017 ACC/AHA High Blood Pressure Clinical Practice Guideline",
            "organization": "AHA / ACC / Task Force",
            "topics": ["blood pressure", "hypertension", "systolic", "diastolic", "lifestyle", "ace inhibitor"],
            "section": "Section 3.1: Definition and Classification of High BP",
            "recommendation": "Target blood pressure for adults with established CAD or 10-year ASCVD risk ≥10% is <130/80 mm Hg using nonpharmacological therapy and antihypertensive medication.",
            "evidence_grade": "Class I, Level B-R",
            "year": 2017,
            "url": "https://www.ahajournals.org/doi/10.1161/HYP.0000000000000065"
        },
        {
            "id": "ADA-2024-DM-CVD",
            "title": "ADA Standards of Care in Diabetes — Cardiovascular Disease and Risk Management 2024",
            "organization": "American Diabetes Association",
            "topics": ["diabetes", "hba1c", "blood sugar", "fasting glucose", "sglt2", "glp-1"],
            "section": "Section 10: Cardiovascular Disease and Risk Management",
            "recommendation": "In adults with type 2 diabetes and established ASCVD or high cardiovascular risk, SGLT2 inhibitors or GLP-1 receptor agonists with proven CVD benefit are recommended independent of baseline HbA1c.",
            "evidence_grade": "Class I, Level A",
            "year": 2024,
            "url": "https://diabetesjournals.org/care/issue/47/Supplement_1"
        }
    ]

    @classmethod
    def search_guidelines(cls, query: str) -> List[Dict[str, Any]]:
        """Search guideline database by medical keyword or clinical topic."""
        q = query.lower()
        results = []
        for g in cls.GUIDELINES_DB:
            score = 0
            if any(t in q for t in g["topics"]):
                score += 3
            if any(word in g["title"].lower() for word in q.split()):
                score += 2
            if any(word in g["recommendation"].lower() for word in q.split()):
                score += 1
            if score > 0 or not query.strip():
                results.append({**g, "relevance_score": score})

        results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        return results
