"""Streaming multiclass metrics. Confusion rows=true, columns=prediction."""

import torch


class ClassificationMetrics:
    def __init__(self, classes):
        self.classes = tuple(classes)
        self.confusion = torch.zeros((len(classes), len(classes)), dtype=torch.long)

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        size = len(self.classes)
        if logits.shape != (len(labels), size) or labels.ndim != 1 or labels.dtype != torch.long:
            raise ValueError("Metrics require logits [B, C] and long labels [B]")
        if torch.any((labels < 0) | (labels >= size)):
            raise ValueError("Label index out of range")
        predictions = logits.detach().argmax(dim=1).cpu()
        indices = labels.detach().cpu() * size + predictions
        self.confusion += torch.bincount(indices, minlength=size * size).reshape(size, size)

    def compute(self):
        matrix = self.confusion.double()
        true_positive = matrix.diag()
        support = matrix.sum(dim=1)
        predicted = matrix.sum(dim=0)
        precision = true_positive / predicted.clamp_min(1)
        recall = true_positive / support.clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        count = int(support.sum())
        if count == 0:
            raise ValueError("Cannot evaluate an empty loader")
        result = {"accuracy": float(true_positive.sum() / count), "num_samples": count}
        for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
            result[f"macro_{name}"] = float(values.mean())
            result[f"weighted_{name}"] = float((values * support).sum() / count)
        result["class_wise"] = {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(self.classes)
        }
        result["confusion_matrix"] = self.confusion.tolist()
        result["class_order"] = list(self.classes)
        return result
