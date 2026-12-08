"""Automated research report generation (ReportLab PDF, CSV predictions, JSON artifact)."""

import base64
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import settings
from app.services.dataset_service import dataset_service
from app.services.evaluation_service import evaluation_service
from app.services.explainability_service import explainability_service
from app.services.training_service import training_service


def _decode_data_url_bytes(data_url: str) -> bytes:
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


class ReportService:
    """Generates downloadable PDF, CSV, and JSON research reports from real experiment data."""

    def generate_json_report(self, experiment_id: Optional[str] = None) -> Dict[str, Any]:
        exp_row = training_service.resolve_experiment(experiment_id, require_checkpoint=True)
        exp_id = exp_row["experiment_id"]
        ds_overview = dataset_service.get_overview(exp_row["dataset_id"])
        eval_resp = evaluation_service.evaluate(experiment_id=exp_id)
        pred_rows = evaluation_service.get_test_prediction_rows(experiment_id=exp_id)

        payload: Dict[str, Any] = {
            "project": {
                "name": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
            "experiment": {
                "experiment_id": exp_id,
                "status": exp_row["status"],
                "created_at": exp_row["created_at"],
                "completed_at": exp_row["completed_at"],
                "duration_seconds": float(exp_row["duration_seconds"]),
                "random_seed": int(exp_row["random_seed"]),
                "best_epoch": exp_row["best_epoch"],
                "checkpoint_path": exp_row["checkpoint_path"],
            },
            "dataset": ds_overview.model_dump(),
            "architecture": json.loads(exp_row["architecture_json"] or "{}"),
            "training_parameters": json.loads(exp_row["hyperparameters_json"] or "{}"),
            "training_history": json.loads(exp_row["history_json"] or "[]"),
            "validation_metrics": json.loads(exp_row["val_metrics_json"] or "{}"),
            "evaluation_metrics": {
                "evaluated_split": eval_resp.evaluated_split,
                "test_sample_count": eval_resp.test_sample_count,
                "threshold": eval_resp.threshold,
                "accuracy": eval_resp.accuracy,
                "precision": eval_resp.precision,
                "recall": eval_resp.recall,
                "f1_score": eval_resp.f1_score,
                "specificity": eval_resp.specificity,
                "roc_auc": eval_resp.roc_auc,
                "confusion_matrix": eval_resp.confusion_matrix,
                "classification_report": eval_resp.classification_report,
            },
            "test_predictions": [r.model_dump() for r in pred_rows],
        }
        return payload

    def generate_csv_report(self, experiment_id: Optional[str] = None) -> str:
        rows = evaluation_service.get_test_prediction_rows(experiment_id=experiment_id)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "image_filename",
                "actual_label",
                "predicted_label",
                "dog_probability",
                "cat_probability",
                "classification_status",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.filename,
                    row.actual_label,
                    row.predicted_label,
                    f"{row.dog_probability:.6f}",
                    f"{row.cat_probability:.6f}",
                    "Correct" if row.correct else "Incorrect",
                ]
            )
        return output.getvalue()

    def generate_pdf_report(self, experiment_id: Optional[str] = None) -> bytes:
        report_data = self.generate_json_report(experiment_id=experiment_id)
        exp = report_data["experiment"]
        ds = report_data["dataset"]
        arch = report_data["architecture"]
        hparams = report_data["training_parameters"]
        val_m = report_data["validation_metrics"]
        eval_m = report_data["evaluation_metrics"]
        history: List[Dict[str, Any]] = report_data["training_history"]

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=0.6 * inch,
            rightMargin=0.6 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
            title=f"Vision AI Laboratory Report - {exp['experiment_id']}",
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "LabTitle",
            parent=styles["Title"],
            fontSize=18,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "LabH2",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#0E7490"),
            spaceBefore=10,
            spaceAfter=4,
        )
        body_style = styles["BodyText"]
        body_style.fontSize = 9.5

        story: List[Any] = [
            Paragraph("VISION AI LABORATORY — EXPERIMENT REPORT", title_style),
            Paragraph(
                f"Experiment ID: <b>{exp['experiment_id']}</b> | Generated: {report_data['project']['generated_at']}",
                body_style,
            ),
            Spacer(1, 8),
        ]

        def make_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
            tbl = Table(data, colWidths=col_widths, hAlign="LEFT")
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            return tbl

        # 1. Dataset Details & Splits
        story.append(Paragraph("1. Dataset Summary & Deterministic 80/10/10 Split", h2_style))
        ds_table = [
            ["Field", "Value", "Field", "Value"],
            ["Dataset ID", ds["dataset_id"], "Version", f"v{ds['version_number']}"],
            ["Manifest Hash", ds["manifest_hash"][:20] + "...", "Source", f"{ds['source_type']} ({ds['source_name']})"],
            ["Accepted Images", str(ds["total_accepted"]), "Rejected / Dup", f"{ds['total_rejected']} / {ds['total_duplicates']}"],
            ["Cat / Dog Count", f"{ds['cat_count']} / {ds['dog_count']}", "Train / Val / Test", f"{ds['train_count']} / {ds['val_count']} / {ds['test_count']}"],
        ]
        story.append(make_table(ds_table, [1.3 * inch, 2.2 * inch, 1.3 * inch, 2.2 * inch]))

        # 2. CNN Architecture
        story.append(Paragraph("2. Exact 3-Conv2D CNN Architecture", h2_style))
        story.append(
            Paragraph(
                f"Total Trainable Parameters: <b>{arch.get('trainable_params', 4287809):,}</b> | "
                f"Conv2D Layers: <b>{arch.get('conv2d_layer_count', 3)}</b> | "
                f"Loss: <b>BinaryCrossentropy</b> | Optimizer: <b>Adam</b>",
                body_style,
            )
        )
        arch_rows: List[List[Any]] = [["Layer", "Type", "Output Shape", "Parameters"]]
        for layer in arch.get("layers", []):
            arch_rows.append(
                [
                    layer["name"],
                    layer["layer_type"],
                    str(layer["output_shape"]),
                    f"{layer['params']:,}",
                ]
            )
        story.append(make_table(arch_rows, [1.8 * inch, 1.6 * inch, 2.2 * inch, 1.4 * inch]))

        # 3. Training Configuration & History
        story.append(Paragraph("3. Training Configuration & Epoch History", h2_style))
        story.append(
            Paragraph(
                f"Epochs: {hparams.get('epochs')} | Batch Size: {hparams.get('batch_size')} | "
                f"LR: {hparams.get('learning_rate')} | Seed: {exp['random_seed']} | "
                f"Augmentation: {hparams.get('data_augmentation')} | Best Epoch: {exp['best_epoch']} | "
                f"Duration: {exp['duration_seconds']:.2f}s",
                body_style,
            )
        )
        if history:
            hist_rows: List[List[Any]] = [["Epoch", "Train Loss", "Train Acc", "Val Loss", "Val Acc"]]
            for h in history[:20]:
                hist_rows.append(
                    [
                        str(h["epoch"]),
                        f"{h['loss']:.4f}",
                        f"{h['accuracy']:.4f}",
                        f"{h['val_loss']:.4f}",
                        f"{h['val_accuracy']:.4f}",
                    ]
                )
            story.append(make_table(hist_rows, [0.9 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch, 1.6 * inch]))

        # 4. Validation & Untouched Testing Performance
        story.append(Paragraph("4. Validation & Untouched Test-Set Evaluation", h2_style))
        metrics_rows = [
            ["Metric", "Value", "Metric", "Value"],
            ["Best Val Loss", f"{val_m.get('val_loss', 0.0):.4f}", "Best Val Accuracy", f"{val_m.get('val_accuracy', 0.0):.4f}"],
            ["Test Accuracy", f"{eval_m['accuracy']:.4f}", "Test Precision", f"{eval_m['precision']:.4f}"],
            ["Test Recall", f"{eval_m['recall']:.4f}", "Test F1-Score", f"{eval_m['f1_score']:.4f}"],
            ["Test Specificity", f"{eval_m['specificity']:.4f}", "Test ROC-AUC", f"{eval_m['roc_auc']:.4f}"],
        ]
        story.append(make_table(metrics_rows, [1.6 * inch, 1.9 * inch, 1.6 * inch, 1.9 * inch]))

        cm = eval_m["confusion_matrix"]
        story.append(Spacer(1, 6))
        story.append(Paragraph("Confusion Matrix (Untouched Test Split)", body_style))
        cm_rows = [
            ["Actual \\ Predicted", "Cat (0)", "Dog (1)"],
            ["Cat (0)", str(cm[0][0]), str(cm[0][1])],
            ["Dog (1)", str(cm[1][0]), str(cm[1][1])],
        ]
        story.append(make_table(cm_rows, [2.0 * inch, 2.0 * inch, 2.0 * inch]))

        # 5. Optional real Grad-CAM example from first test image
        test_records = dataset_service.get_split_records(ds["dataset_id"], "test")
        if test_records:
            sample_rec = test_records[0]
            sample_path = Path(sample_rec["stored_path"])
            if sample_path.exists():
                gcam = explainability_service.generate_gradcam(
                    raw_bytes=sample_path.read_bytes(),
                    filename=sample_rec["filename"],
                    target_class=sample_rec["label"],
                    experiment_id=exp["experiment_id"],
                )
                story.append(Paragraph("5. Grad-CAM Visual Explainability Example (conv2d_3)", h2_style))
                story.append(
                    Paragraph(
                        f"Sample: {sample_rec['filename']} | Actual: {sample_rec['label']} | "
                        f"Predicted: {gcam.predicted_class} (P(Dog)={gcam.dog_probability:.4f})",
                        body_style,
                    )
                )
                orig_rl = RLImage(io.BytesIO(_decode_data_url_bytes(gcam.original_image_data_url)), width=1.8 * inch, height=1.8 * inch)
                heat_rl = RLImage(io.BytesIO(_decode_data_url_bytes(gcam.heatmap_data_url)), width=1.8 * inch, height=1.8 * inch)
                over_rl = RLImage(io.BytesIO(_decode_data_url_bytes(gcam.overlay_data_url)), width=1.8 * inch, height=1.8 * inch)
                img_tbl = Table(
                    [["Original", "Grad-CAM Heatmap", "Overlay"], [orig_rl, heat_rl, over_rl]],
                    colWidths=[2.2 * inch, 2.2 * inch, 2.2 * inch],
                )
                story.append(img_tbl)

        doc.build(story)
        return buf.getvalue()


report_service = ReportService()
