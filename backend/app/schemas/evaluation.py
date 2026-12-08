"""Pydantic schemas for test-set model evaluation, ROC/PR curves, and misclassifications."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ClassMetrics(BaseModel):
    """Per-class precision, recall, F1-score, and support."""

    precision: float
    recall: float
    f1_score: float
    support: int


class CurvePoint(BaseModel):
    """Single point on ROC or Precision-Recall curve."""

    x: float
    y: float
    threshold: float


class MisclassifiedSample(BaseModel):
    """Details of a misclassified untouched test-set image."""

    image_id: str
    dataset_id: str
    filename: str
    actual_label: str
    predicted_label: str
    dog_probability: float
    cat_probability: float
    classification_error: str
    image_url: str


class TestPredictionRow(BaseModel):
    """Single test sample prediction row used for evaluation & CSV export."""

    image_id: str
    filename: str
    actual_label: str
    predicted_label: str
    dog_probability: float
    cat_probability: float
    correct: bool


class ConfusionMatrixResponse(BaseModel):
    """Confusion matrix computed on the untouched test split."""

    experiment_id: str
    dataset_id: str
    labels: List[str]
    matrix: List[List[int]]  # [[tn, fp], [fn, tp]]
    tn: int
    fp: int
    fn: int
    tp: int


class RocCurveResponse(BaseModel):
    """ROC and Precision-Recall curves computed on the untouched test split."""

    experiment_id: str
    dataset_id: str
    roc_auc: float
    roc_points: List[CurvePoint]
    pr_points: List[CurvePoint]


class EvaluationResponse(BaseModel):
    """Complete untouched test-set evaluation metrics and visualizations."""

    experiment_id: str
    dataset_id: str
    dataset_manifest_hash: str
    evaluated_split: str = "test"
    test_sample_count: int
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    specificity: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    roc_points: List[CurvePoint]
    pr_points: List[CurvePoint]
    classification_report: Dict[str, Any]
    validation_summary: Dict[str, Any]
    training_history: List[Dict[str, Any]]
    misclassified: List[MisclassifiedSample]
    evaluated_at: str
