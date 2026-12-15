import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from src.common.config_manager import ConfigManager
from src.common.logger import Logger
from src.preprocessing.text_normalizer import TextNormalizer

log = Logger(__name__)

class DocumentClassifierONNX:
    """Stateless ONNX document classifier with temperature-scaled probabilities and HITL flag."""

    def __init__(self, model_dir: str | Path | None = None, config: ConfigManager | None = None) -> None:
        """Load the ONNX model, tokenizer, normalizer, and calibration parameters."""
        self.config_mgr = config or ConfigManager()
        resolved_dir = model_dir or self.config_mgr.get("models", {}).get(
            "classifier_onnx_dir", "models/classifier/distilbert_onnx")
        self.model_dir = Path(resolved_dir)

        cfg_path = self.model_dir / "classifier_onnx_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"ONNX config not found: {cfg_path}")
        
        # read from models/classifier/classifier_onnx_config.json
        self.meta: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.labels: list[str] = self.meta["labels"]
        self.max_length: int = int(self.meta.get("max_length", 512))
        self.temperature: float = float(self.meta.get("temperature", 1.0))
        self.threshold: float = float(self.meta.get("confidence_threshold", 0.80))

        self.normalizer = TextNormalizer()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        model_path = self.model_dir / self.meta["model_file"]
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        log.info(f"ONNX classifier ready ({model_path.name}, T={self.temperature}, threshold={self.threshold}).")

    def _calibrated_softmax(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling and return normalized class probabilities.
        onnxruntime return its outputs (logits) as a NumPy array (np.ndarray)"""
        scaled = logits / max(self.temperature, 1e-6)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    def predict(self, text: str, is_normalized: bool = False) -> dict[str, Any]:
        """Classify a single document text and return category, confidence, auto_route, and probabilities."""
        clean_text = text if is_normalized else self.normalizer.normalize(text)
        if not clean_text.strip():
            raise ValueError("Cannot classify an empty text.")

        enc = self.tokenizer(
            [clean_text],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        logits = self.session.run(
            ["logits"],
            {"input_ids": enc["input_ids"].astype(np.int64),
             "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]

        probs = self._calibrated_softmax(logits)[0]
        idx = int(np.argmax(probs))
        confidence = float(probs[idx])

        return {
            "category": self.labels[idx],
            "confidence": round(confidence, 4),
            "auto_route": confidence >= self.threshold,
            "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(self.labels, probs)},
        }
if __name__ == "__main__":
    clf = DocumentClassifierONNX()
    sample = "INVOICE #4021 - Subtotal: $1,200.00 - Tax (10%): $120.00 - Total Due: $1,320.00"
    print(clf.predict(sample))


