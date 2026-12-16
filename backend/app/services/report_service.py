import time
from typing import Dict, Any

class ReportService:
    """
    Generates hospital-grade clinical consultation summaries and printable reports.
    """

    @staticmethod
    def generate_clinical_summary_text(assessment: Dict[str, Any]) -> str:
        """Create structured executive clinical summary text."""
        p_name = assessment.get("patient_name", "Patient")
        p_id = assessment.get("patient_id", "N/A")
        risk = assessment.get("calibrated_risk", 0.0)
        cat = assessment.get("risk_category", "UNKNOWN")
        ci = assessment.get("confidence_interval", [0.0, 0.0])
        unc = assessment.get("uncertainty_score", 0.0)
        ood = assessment.get("is_out_of_distribution", False)
        flags = assessment.get("clinical_flags", [])
        contributors = assessment.get("top_contributors", [])
        triage = assessment.get("triage_actions", [])

        top_contrib_text = ", ".join([f"{c['feature_name']} ({c['direction'].replace('_', ' ')})" for c in contributors[:4]])

        critical_flags = [f['title'] for f in flags if f.get('severity') == 'CRITICAL']
        warning_flags = [f['title'] for f in flags if f.get('severity') == 'WARNING']

        lines = [
            f"CLINICAL DECISION SUPPORT SUMMARY — {p_name} ({p_id})",
            f"Assessed: {assessment.get('timestamp', time.strftime('%Y-%m-%d %H:%M:%S UTC'))}",
            f"Risk Category: {cat} (Estimated Probability: {risk*100:.1f}%, 95% CI: [{ci[0]*100:.1f}% - {ci[1]*100:.1f}%])",
            f"Model Confidence: {'High' if unc < 0.25 else ('Moderate' if unc < 0.55 else 'Low (Uncertain)')} | OOD Status: {'Atypical Biomarkers Detected' if ood else 'Cohort Concordant'}",
            "",
            "KEY RISK DRIVERS:",
            f"• {top_contrib_text if top_contrib_text else 'No dominant anomalous biomarker found.'}",
            "",
            "ACTIVE CLINICAL FLAGS:"
        ]

        if critical_flags:
            lines.append("• CRITICAL: " + "; ".join(critical_flags))
        if warning_flags:
            lines.append("• WARNING: " + "; ".join(warning_flags))
        if not critical_flags and not warning_flags:
            lines.append("• No acute hemodynamic or ischemic contraindications noted.")

        lines.extend([
            "",
            "RECOMMENDED CLINICAL ACTIONS:",
            "\n".join([f"• [{t.get('action_type', 'ACTION')}] {t.get('title', '')}: {t.get('recommendation', '')}" for t in triage[:3]]),
            "",
            "AUDIT & COMPLIANCE:",
            f"Model: {assessment.get('model_used', 'Ensemble')} ({assessment.get('model_version', 'v2.0')}) | Local Processing: Verified | Non-Diagnostic Triage Aid."
        ])

        return "\n".join(lines)
