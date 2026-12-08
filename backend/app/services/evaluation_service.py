"""Untouched test-set evaluation, confusion matrix, ROC/PR curves, and misclassification analysis."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import keras
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.core.config import settings
from app.core.database import db
from app.core.logging import get_logger
from app.schemas.evaluation import (
    ConfusionMatrixResponse,
    CurvePoint,
    EvaluationResponse,
    MisclassifiedSample,
    RocCurveResponse,
    TestPredictionRow,
)
from app.services.dataset_service import dataset_service
from app.services.model_service import verify_model_architecture
from app.services.preprocessing import preprocess_image_path
from app.services.training_service import training_service

logger = get_logger(__name__)


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return default
    return round(f, 6)


class EvaluationService:
    """Computes and persists evaluation metrics strictly on the untouched testing split."""

    def evaluate(
        self,
        experiment_id: Optional[str] = None,
        force_recompute: bool = False,
    ) -> EvaluationResponse:
        exp_row = training_service.resolve_experiment(experiment_id, require_checkpoint=True)
        exp_id = exp_row["experiment_id"]
        dataset_id = exp_row["dataset_id"]
        eval_cache_path = settings.REPORTS_DIR / f"eval_{exp_id}.json"

        if not force_recompute and eval_cache_path.exists():
            cached = json.loads(eval_cache_path.read_text(encoding="utf-8"))
            return EvaluationResponse(**cached["evaluation"])

        test_records = dataset_service.get_split_records(dataset_id, "test")
        if not test_records:
            raise ValueError(f"No untouched test images found for dataset '{dataset_id}'.")

        x_list: List[np.ndarray] = []
        y_list: List[int] = []
        for rec in test_records:
            tensor, label = preprocess_image_path(Path(rec["stored_path"]), label=int(rec["label_index"]))
            x_list.append(tensor)
            y_list.append(int(label))

        x_test = np.stack(x_list, axis=0).astype(np.float32)
        y_true = np.asarray(y_list, dtype=np.int32)

        checkpoint_path = Path(exp_row["checkpoint_path"])
        model = keras.models.load_model(checkpoint_path)
        try:
            verify_model_architecture(model)
            y_prob = model.predict(x_test, verbose=0).reshape(-1)
        finally:
            keras.backend.clear_session()

        threshold = settings.CLASSIFICATION_THRESHOLD
        y_pred = (y_prob >= threshold).astype(np.int32)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())

        accuracy = _safe_float(accuracy_score(y_true, y_pred))
        precision = _safe_float(precision_score(y_true, y_pred, zero_division=0))
        recall = _safe_float(recall_score(y_true, y_pred, zero_division=0))
        f1 = _safe_float(f1_score(y_true, y_pred, zero_division=0))
        specificity = _safe_float(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

        unique_classes = set(int(v) for v in y_true)
        if len(unique_classes) >= 2:
            roc_auc = _safe_float(roc_auc_score(y_true, y_prob))
            fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
            roc_points = [
                CurvePoint(x=_safe_float(fx), y=_safe_float(ty), threshold=_safe_float(th, 1.0))
                for fx, ty, th in zip(fpr, tpr, roc_thresh)
            ]
            pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_true, y_prob)
            # precision_recall_curve returns N+1 points and N thresholds
            padded_thresh = list(pr_thresh) + [1.0]
            pr_points = [
                CurvePoint(x=_safe_float(rc), y=_safe_float(pr), threshold=_safe_float(th, 1.0))
                for pr, rc, th in zip(pr_prec, pr_rec, padded_thresh)
            ]
        else:
            roc_auc = 0.5
            roc_points = [CurvePoint(x=0.0, y=0.0, threshold=1.0), CurvePoint(x=1.0, y=1.0, threshold=0.0)]
            pr_points = [CurvePoint(x=0.0, y=1.0, threshold=1.0), CurvePoint(x=1.0, y=0.5, threshold=0.0)]

        cls_report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Cat", "Dog"],
            output_dict=True,
            zero_division=0,
        )

        misclassified: List[MisclassifiedSample] = []
        prediction_rows: List[TestPredictionRow] = []

        for rec, true_idx, pred_idx, prob_val in zip(test_records, y_true, y_pred, y_prob):
            dog_prob = _safe_float(prob_val)
            cat_prob = _safe_float(1.0 - dog_prob)
            actual_label = "Dog" if int(true_idx) == 1 else "Cat"
            predicted_label = "Dog" if int(pred_idx) == 1 else "Cat"
            is_correct = actual_label == predicted_label

            prediction_rows.append(
                TestPredictionRow(
                    image_id=rec["image_id"],
                    filename=rec["filename"],
                    actual_label=actual_label,
                    predicted_label=predicted_label,
                    dog_probability=dog_prob,
                    cat_probability=cat_prob,
                    correct=is_correct,
                )
            )
            if not is_correct:
                err_desc = "False Positive (Predicted Dog, Actual Cat)" if predicted_label == "Dog" else "False Negative (Predicted Cat, Actual Dog)"
                misclassified.append(
                    MisclassifiedSample(
                        image_id=rec["image_id"],
                        dataset_id=dataset_id,
                        filename=rec["filename"],
                        actual_label=actual_label,
                        predicted_label=predicted_label,
                        dog_probability=dog_prob,
                        cat_probability=cat_prob,
                        classification_error=err_desc,
                        image_url=f"/api/dataset/images/{dataset_id}/{rec['image_id']}/file",
                    )
                )

        evaluated_at = datetime.now(timezone.utc).isoformat()
        val_summary = json.loads(exp_row["val_metrics_json"] or "{}")
        training_history = json.loads(exp_row["history_json"] or "[]")

        eval_resp = EvaluationResponse(
            experiment_id=exp_id,
            dataset_id=dataset_id,
            dataset_manifest_hash=exp_row["dataset_manifest_hash"],
            evaluated_split="test",
            test_sample_count=len(test_records),
            threshold=threshold,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            specificity=specificity,
            roc_auc=roc_auc,
            confusion_matrix=[[tn, fp], [fn, tp]],
            roc_points=roc_points,
            pr_points=pr_points,
            classification_report=cls_report,
            validation_summary=val_summary,
            training_history=training_history,
            misclassified=misclassified,
            evaluated_at=evaluated_at,
        )

        # Persist summary to SQLite and detailed artifact to reports cache
        settings.ensure_directories()
        eval_cache_path.write_text(
            json.dumps(
                {
                    "evaluation": eval_resp.model_dump(),
                    "prediction_rows": [r.model_dump() for r in prediction_rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        test_summary = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "specificity": specificity,
            "roc_auc": roc_auc,
            "test_sample_count": len(test_records),
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "evaluated_at": evaluated_at,
        }
        db.execute(
            "UPDATE experiments SET test_metrics_json = ? WHERE experiment_id = ?",
            (json.dumps(test_summary), exp_id),
        )
        logger.info(
            "Evaluated experiment %s on %d untouched test images: acc=%.4f, f1=%.4f, auc=%.4f",
            exp_id,
            len(test_records),
            accuracy,
            f1,
            roc_auc,
        )
        return eval_resp

    def get_confusion_matrix(self, experiment_id: Optional[str] = None) -> ConfusionMatrixResponse:
        eval_resp = self.evaluate(experiment_id=experiment_id)
        tn, fp = eval_resp.confusion_matrix[0]
        fn, tp = eval_resp.confusion_matrix[1]
        return ConfusionMatrixResponse(
            experiment_id=eval_resp.experiment_id,
            dataset_id=eval_resp.dataset_id,
            labels=["Cat", "Dog"],
            matrix=eval_resp.confusion_matrix,
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
        )

    def get_roc_curves(self, experiment_id: Optional[str] = None) -> RocCurveResponse:
        eval_resp = self.evaluate(experiment_id=experiment_id)
        return RocCurveResponse(
            experiment_id=eval_resp.experiment_id,
            dataset_id=eval_resp.dataset_id,
            roc_auc=eval_resp.roc_auc,
            roc_points=eval_resp.roc_points,
            pr_points=eval_resp.pr_points,
        )

    def get_misclassified(self, experiment_id: Optional[str] = None) -> List[MisclassifiedSample]:
        eval_resp = self.evaluate(experiment_id=experiment_id)
        return eval_resp.misclassified

    def get_test_prediction_rows(self, experiment_id: Optional[str] = None) -> List[TestPredictionRow]:
        eval_resp = self.evaluate(experiment_id=experiment_id)
        eval_cache_path = settings.REPORTS_DIR / f"eval_{eval_resp.experiment_id}.json"
        cached = json.loads(eval_cache_path.read_text(encoding="utf-8"))
        return [TestPredictionRow(**r) for r in cached["prediction_rows"]]


evaluation_service = EvaluationService()
