import os, json, numpy
from datetime import datetime


class ClassLossAccumulator:
    def __init__(self, class_names, class_weights):
        self.class_names = list(class_names)
        if hasattr(class_weights, "detach"):
            class_weights = class_weights.detach().cpu().numpy()
        self.class_weights = numpy.asarray(class_weights, dtype=numpy.float64)
        if self.class_weights.ndim != 1 or len(self.class_names) != len(self.class_weights):
            raise ValueError("class_names and class_weights must have the same length")
        self.loss_numerators = numpy.zeros(len(self.class_names), dtype=numpy.float64)
        self.num_positives = 0.0
        self.batch_count = 0

    def add_batch(self, per_class_loss, num_positives):
        if hasattr(per_class_loss, "detach"):
            per_class_loss = per_class_loss.detach().cpu().numpy()
        per_class_loss = numpy.asarray(per_class_loss, dtype=numpy.float64)
        if per_class_loss.shape != self.loss_numerators.shape:
            raise ValueError("per_class_loss must have one value per class")
        if hasattr(num_positives, "detach"):
            num_positives = num_positives.detach().cpu().item()
        num_positives = float(num_positives)
        if num_positives < 0:
            raise ValueError("num_positives must be non-negative")

        # focal_loss divides by positive count unless the batch has no positives.
        self.loss_numerators += per_class_loss * num_positives if num_positives else per_class_loss
        self.num_positives += num_positives
        self.batch_count += 1

    def summary(self):
        if self.batch_count == 0:
            raise ValueError("cannot summarize an empty debug pass")
        if self.num_positives:
            raw_class_loss = self.loss_numerators / self.num_positives
        else:
            raw_class_loss = self.loss_numerators
        return {
            "classes": self.class_names,
            "raw_class_loss": raw_class_loss.tolist(),
            "weighted_class_loss": (raw_class_loss * self.class_weights).tolist(),
            "num_batches": self.batch_count,
            "num_positives": int(self.num_positives),
        }


class DebugLogger:
    def __init__(self, log_name=None, log_dir="debug_logs"):
        os.makedirs(log_dir, exist_ok=True)
        if log_name is None: log_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(log_dir, f"debug_{log_name}.jsonl")

    def log(self, data: dict):
        # Convert tensors → lists
        safe_data = {}
        for k, v in data.items():
            if hasattr(v, "detach"):
                safe_data[k] = v.detach().cpu().numpy().tolist()
            else:
                safe_data[k] = v
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(safe_data) + "\n")