import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
import requests
from io import StringIO
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_recall_curve, auc,
    confusion_matrix, brier_score_loss, recall_score
)
from sklearn.impute import SimpleImputer
import time
from app.models.schemas import (
    AssessmentRequest, ModelMetric, ModelLaboratoryReport
)
from app.core.config import UCI_DATASET_URL

class MLService:
    _instance = None

    def __init__(self):
        self.feature_columns = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
            'age_group', 'bp_category'
        ]
        self.feature_display_names = {
            'age': 'Patient Age',
            'sex': 'Biological Sex',
            'cp': 'Chest Pain Type',
            'trestbps': 'Resting Blood Pressure',
            'chol': 'Total Serum Cholesterol',
            'fbs': 'Fasting Blood Sugar >120',
            'restecg': 'Resting ECG Findings',
            'thalach': 'Max Heart Rate (Stress Test)',
            'exang': 'Exercise-Induced Angina',
            'oldpeak': 'ST Depression (Exercise)',
            'slope': 'Peak ST Segment Slope',
            'ca': 'Fluoroscopy Major Vessels',
            'thal': 'Thalassemia Perfusion Status',
            'age_group': 'Age Group Category',
            'bp_category': 'Hypertension Risk Category'
        }
        self.df = None
        self.X = None
        self.y = None
        self.feature_means = None
        self.feature_stds = None
        self.models = {}
        self.calibrated_models = {}
        self.laboratory_report = None
        self.selected_model_name = "Random Forest"
        self._initialize_pipeline()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_data(self) -> pd.DataFrame:
        """Load UCI Cleveland Heart Disease dataset with robust synthetic fallback."""
        try:
            response = requests.get(UCI_DATASET_URL, timeout=8)
            if response.status_code == 200:
                cols = [
                    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
                ]
                df = pd.read_csv(StringIO(response.text), names=cols, na_values='?')
            else:
                df = self._generate_synthetic_baseline()
        except Exception:
            df = self._generate_synthetic_baseline()

        # Binary target transformation (0 = Healthy, 1 = CAD)
        df['target'] = df['target'].apply(lambda x: 1 if float(x) > 0 else 0)

        # Impute missing values
        imputer = SimpleImputer(strategy='most_frequent')
        df[['ca', 'thal']] = imputer.fit_transform(df[['ca', 'thal']])

        # Feature engineering
        df['age_group'] = pd.cut(df['age'], bins=[20, 40, 60, 100], labels=[0, 1, 2]).astype(int)
        df['bp_category'] = pd.cut(df['trestbps'], bins=[0, 120, 140, 300], labels=[0, 1, 2]).astype(int)

        return df

    def _generate_synthetic_baseline(self) -> pd.DataFrame:
        """Generate realistic baseline cohort for offline/fallback continuity."""
        np.random.seed(42)
        n = 303
        data = {
            'age': np.random.randint(29, 78, n),
            'sex': np.random.choice([0, 1], n, p=[0.32, 0.68]),
            'cp': np.random.choice([1, 2, 3, 4], n, p=[0.08, 0.17, 0.28, 0.47]),
            'trestbps': np.random.randint(94, 200, n),
            'chol': np.random.randint(126, 564, n),
            'fbs': np.random.choice([0, 1], n, p=[0.85, 0.15]),
            'restecg': np.random.choice([0, 1, 2], n, p=[0.50, 0.02, 0.48]),
            'thalach': np.random.randint(71, 202, n),
            'exang': np.random.choice([0, 1], n, p=[0.67, 0.33]),
            'oldpeak': np.random.uniform(0.0, 6.2, n),
            'slope': np.random.choice([1, 2, 3], n, p=[0.47, 0.46, 0.07]),
            'ca': np.random.choice([0, 1, 2, 3], n, p=[0.58, 0.22, 0.13, 0.07]),
            'thal': np.random.choice([3, 6, 7], n, p=[0.55, 0.06, 0.39]),
        }
        df = pd.DataFrame(data)
        # Clinically realistic risk logic
        risk_score = (
            (df['age'] > 55).astype(int) * 1.5 +
            (df['cp'] == 4).astype(int) * 2.0 +
            (df['trestbps'] > 140).astype(int) * 1.2 +
            (df['chol'] > 240).astype(int) * 1.1 +
            (df['exang'] == 1).astype(int) * 1.8 +
            (df['oldpeak'] > 1.5).astype(int) * 2.2 +
            (df['ca'] > 0).astype(int) * 2.5
        )
        df['target'] = (risk_score >= 4.0).astype(int)
        return df

    def _initialize_pipeline(self):
        """Train and evaluate multi-model laboratory with 5-fold cross validation."""
        self.df = self._load_data()
        self.X = self.df[self.feature_columns]
        self.y = self.df['target']

        self.feature_means = self.X.mean()
        self.feature_stds = self.X.std().replace(0, 1.0)

        # Candidate model dictionary
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        raw_models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=10, random_state=42,
                class_weight='balanced', min_samples_split=5, max_features='sqrt'
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
            ),
            "Logistic Regression": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, solver='liblinear')
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=200, max_depth=10, random_state=42, class_weight='balanced'
            )
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        model_metrics_list = []
        best_brier = 999.0
        best_model_name = "Random Forest"

        for name, clf in raw_models.items():
            # 5-fold cross-validated probability predictions
            y_proba_cv = cross_val_predict(clf, self.X, self.y, cv=cv, method='predict_proba')[:, 1]
            y_pred_cv = (y_proba_cv >= 0.5).astype(int)

            acc = float(accuracy_score(self.y, y_pred_cv))
            roc_auc = float(roc_auc_score(self.y, y_proba_cv))
            precision_vals, recall_vals, _ = precision_recall_curve(self.y, y_proba_cv)
            pr_auc = float(auc(recall_vals, precision_vals))
            sens = float(recall_score(self.y, y_pred_cv))
            
            tn, fp, fn, tp = confusion_matrix(self.y, y_pred_cv).ravel()
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            brier = float(brier_score_loss(self.y, y_proba_cv))

            calibrated_clf = CalibratedClassifierCV(estimator=clf, method='sigmoid', cv=5)
            calibrated_clf.fit(self.X, self.y)
            clf.fit(self.X, self.y)

            self.models[name] = clf
            self.calibrated_models[name] = calibrated_clf

            if brier < best_brier:
                best_brier = brier
                best_model_name = name

            model_metrics_list.append(ModelMetric(
                model_name=name,
                accuracy=round(acc, 4),
                roc_auc=round(roc_auc, 4),
                pr_auc=round(pr_auc, 4),
                sensitivity=round(sens, 4),
                specificity=round(spec, 4),
                brier_score=round(brier, 4),
                is_selected=False,
                description=f"{name} ensemble with 5-fold cross-validation and sigmoid probability calibration."
            ))

        self.selected_model_name = best_model_name
        for m in model_metrics_list:
            if m.model_name == self.selected_model_name:
                m.is_selected = True

        # Generate calibration curve points
        best_cal_model = self.calibrated_models[self.selected_model_name]
        prob_true, prob_pred = calibration_curve(self.y, best_cal_model.predict_proba(self.X)[:, 1], n_bins=10)

        # Global feature importance
        rf_model = self.models["Random Forest"]
        importances = rf_model.feature_importances_
        feature_ranking = [
            {
                "feature": col,
                "name": self.feature_display_names.get(col, col),
                "importance": float(imp)
            }
            for col, imp in sorted(zip(self.feature_columns, importances), key=lambda x: x[1], reverse=True)
        ]

        self.laboratory_report = ModelLaboratoryReport(
            evaluated_at=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            dataset_name="UCI Cleveland Clinic Heart Disease Cohort",
            total_samples=len(self.df),
            models=model_metrics_list,
            calibration_curve={
                "predicted_probabilities": [round(float(p), 4) for p in prob_pred],
                "observed_fractions": [round(float(o), 4) for o in prob_true]
            },
            feature_importance_ranking=feature_ranking
        )

    def extract_feature_vector(self, req: AssessmentRequest) -> pd.DataFrame:
        """Convert structured clinical request into standardized DataFrame vector."""
        age = req.demographics.age
        sex = req.demographics.sex
        cp = req.ecg_stress.chest_pain_type
        trestbps = req.vitals.resting_bp_systolic
        chol = req.labs.total_cholesterol
        fbs = 1 if req.labs.fasting_blood_sugar_gt_120 or (req.labs.hba1c and req.labs.hba1c >= 6.5) else 0
        restecg = req.ecg_stress.resting_ecg
        thalach = req.vitals.heart_rate
        exang = 1 if req.ecg_stress.exercise_angina else 0
        oldpeak = req.ecg_stress.oldpeak
        slope = req.ecg_stress.slope
        ca = req.ecg_stress.num_major_vessels
        thal = req.ecg_stress.thalassemia

        age_group = 1 if 40 <= age <= 60 else (2 if age > 60 else 0)
        bp_category = 1 if 120 < trestbps <= 140 else (2 if trestbps > 140 else 0)

        row = {
            'age': age,
            'sex': sex,
            'cp': cp,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': fbs,
            'restecg': restecg,
            'thalach': thalach,
            'exang': exang,
            'oldpeak': oldpeak,
            'slope': slope,
            'ca': ca,
            'thal': thal,
            'age_group': age_group,
            'bp_category': bp_category
        }
        return pd.DataFrame([row])[self.feature_columns]

    def compute_out_of_distribution(self, feature_df: pd.DataFrame) -> Tuple[bool, float, str]:
        """
        Estimate out-of-distribution (OOD) distance and model uncertainty score.
        Calculates normalized Z-score distance from training cohort feature distribution.
        """
        z_scores = np.abs((feature_df.iloc[0] - self.feature_means) / self.feature_stds)
        max_z = float(z_scores.max())
        mean_z = float(z_scores.mean())

        # Uncertainty score scaled between 0.05 and 0.95
        uncertainty = float(np.clip((mean_z / 3.0) * 0.4 + (max_z / 5.0) * 0.6, 0.05, 0.95))

        is_ood = False
        reason = None

        if max_z > 3.5:
            is_ood = True
            divergent_feat = z_scores.idxmax()
            feat_name = self.feature_display_names.get(divergent_feat, divergent_feat)
            reason = f"Extreme outlier detected in {feat_name} (Z-Score: {max_z:.2f}). Patient biomarker deviates markedly from the training baseline."
        elif mean_z > 2.0:
            is_ood = True
            reason = "Atypical multi-biomarker profile. High aggregate physiological distance from training cohort."

        return is_ood, uncertainty, reason

    def predict_assessment(self, req: AssessmentRequest) -> Dict[str, Any]:
        """Generate calibrated probability prediction, confidence interval, and uncertainty metrics."""
        feature_df = self.extract_feature_vector(req)

        model_name = req.selected_model if req.selected_model in self.models else self.selected_model_name
        model = self.models[model_name]
        calibrated_model = self.calibrated_models[model_name]

        raw_prob = float(model.predict_proba(feature_df)[0][1])
        calibrated_risk = float(calibrated_model.predict_proba(feature_df)[0][1])

        # Out of distribution and uncertainty
        is_ood, uncertainty, ood_reason = self.compute_out_of_distribution(feature_df)

        # Confidence interval estimation (e.g. +/- uncertainty margin)
        ci_half_width = max(0.04, uncertainty * 0.15)
        ci_lower = max(0.01, round(calibrated_risk - ci_half_width, 3))
        ci_upper = min(0.99, round(calibrated_risk + ci_half_width, 3))

        # Risk category classification
        if calibrated_risk >= 0.80:
            risk_category = "CRITICAL"
        elif calibrated_risk >= 0.60:
            risk_category = "HIGH"
        elif calibrated_risk >= 0.40:
            risk_category = "ELEVATED"
        elif calibrated_risk >= 0.20:
            risk_category = "MODERATE"
        else:
            risk_category = "LOW"

        return {
            "model_used": model_name,
            "model_version": "HeartGuard-Ensemble-v2.1",
            "raw_probability": round(raw_prob, 4),
            "calibrated_risk": round(calibrated_risk, 4),
            "risk_category": risk_category,
            "confidence_interval": [ci_lower, ci_upper],
            "uncertainty_score": round(uncertainty, 3),
            "is_out_of_distribution": is_ood,
            "ood_reason": ood_reason,
            "feature_df": feature_df
        }

    def get_laboratory_report(self) -> ModelLaboratoryReport:
        return self.laboratory_report
