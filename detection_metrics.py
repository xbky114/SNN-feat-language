"""COCO AP50 and GT-path statistics for one detector readout."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sqlite3

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms


def _original_xywh(boxes, target):
    width, height = target["width"], target["height"]
    if "resized_size" in target:
        # Older resize-then-pad transforms recorded the rounded short edge.
        resized_w, resized_h = target["resized_size"]
        sx = target["input_size"] * width / resized_w
        sy = target["input_size"] * height / resized_h
    else:
        # OWLv2 pads at the source resolution, so both axes use one scale.
        sx = sy = max(width, height)
    raw_center = boxes.float() * boxes.new_tensor([sx, sy, sx, sy], dtype=torch.float32)
    raw = torch.cat([raw_center[:, :2] - raw_center[:, 2:] / 2, raw_center[:, 2:]], dim=1)

    # Scenic's unpad_box uses the original aspect ratio and clips normalized
    # center and size independently. Its NumPy divisions use float64.
    size = boxes.new_tensor([width, height, width, height], dtype=torch.float64)
    unpadded = (boxes / (size / max(width, height) + 1e-6)).clamp(0, 1)
    xywh = torch.cat([unpadded[:, :2] - unpadded[:, 2:] / 2, unpadded[:, 2:]], dim=1)
    return raw, xywh * size


def _coco(image_id, category_ids, annotations):
    coco = COCO()
    coco.dataset = {
        "images": [{"id": image_id}],
        "categories": [{"id": cat} for cat in category_ids],
        "annotations": annotations,
    }
    coco.createIndex()
    return coco


def _ap50_evaluator(gt=None, dt=None):
    evaluator = COCOeval(gt, dt, iouType="bbox")
    evaluator.params.iouThrs = np.array([0.5])
    evaluator.params.maxDets = [100]
    evaluator.params.areaRng = evaluator.params.areaRng[:1]
    evaluator.params.areaRngLbl = ["all"]
    return evaluator


def _ranked_prefix(scores, count):
    if count == scores.numel():
        return scores.argsort(descending=True, stable=True)
    values, indices = scores.topk(count + 1)
    indices = indices[:count]
    if values[count - 1] == values[count]:
        # Scenic breaks ties by flat patch/query index, even across the cutoff.
        higher = indices[values[:count] > values[count]]
        tied = (scores == values[count]).nonzero().flatten()
        indices = torch.cat([higher, tied[:count - higher.numel()]])
    indices = indices.sort().values
    return indices[scores[indices].argsort(descending=True, stable=True)]


def _top_pairs(logits, boxes=None, nms_iou=None):
    scores = logits.float().sigmoid().flatten()
    total = scores.numel()
    limit = min(300, total)
    if nms_iou is None or not total:
        indices = _ranked_prefix(scores, limit)
        return scores[indices], indices

    # batched_nms expects nonnegative corner coordinates. Translation preserves IoU.
    corners = torch.cat([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], dim=1).float()
    corners = corners - corners.min()
    nclasses = logits.shape[-1]
    count = min(800, total)
    while True:
        indices = _ranked_prefix(scores, count)
        # Unique priorities preserve the tie order on both CPU and CUDA.
        rank = torch.arange(count, 0, -1, device=scores.device, dtype=torch.float32)
        kept = batched_nms(corners[indices // nclasses], rank, indices % nclasses, nms_iou)
        if kept.numel() >= limit or count == total:
            indices = indices[kept[:limit]]
            return scores[indices], indices
        # Lower-ranked pairs cannot suppress earlier survivors. Extend the
        # prefix until its first 300 survivors equal those of exhaustive NMS.
        count = min(2 * count, total)


class DetectionMetrics:
    """Accumulate batches for a single ANN or SNN time step.

    Category insertion order corresponds to query columns and path levels.
    COCO matches are spooled to an anonymous SQLite temporary file so separate
    time steps can stream updates without retaining dense detector outputs.
    """

    def __init__(self, categories, nms_iou=None, *, database=""):
        if nms_iou is not None and not 0 <= nms_iou <= 1:
            raise ValueError("nms_iou must be between 0 and 1")
        self.nms_iou = nms_iou
        self.categories = {level: list(names) for level, names in categories.items()}
        self._columns = {
            level: {cat: col for col, cat in enumerate(ids)}
            for level, ids in self.categories.items()
        }
        self._selected = np.zeros(len(categories), dtype=int)
        self._valid_gt = 0
        self._depth_sum = 0.0
        self._matches = sqlite3.connect(database)
        if database:
            # Workers own private, disposable shard files until they finish successfully.
            self._matches.execute("PRAGMA synchronous = OFF")
            self._matches.execute("PRAGMA journal_mode = MEMORY")
        # An untyped source_id preserves both FSOD integer IDs and iNatLoc
        # string IDs, including distinct numeric-looking strings.
        self._matches.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, source_id UNIQUE)")
        self._matches.execute(
            "CREATE TABLE matches (level TEXT, category INTEGER, image INTEGER, "
            "scores BLOB, matched BLOB, ignored BLOB, gt_ignored BLOB, "
            "PRIMARY KEY(level, category, image)) WITHOUT ROWID"
        )

    def _record_ap(self, image_id, target, level, depth, boxes, logits):
        ids = self.categories[level]
        gt = []
        for i, ann in enumerate(target["annotations"], 1):
            # COCO reserves zero as the no-match sentinel. Remap instance IDs
            # locally for this one-image evaluation, preserving every instance.
            gt.append(dict(ann, id=i, image_id=image_id, category_id=ann["path"][depth]))

        values, indices = _top_pairs(logits, boxes, self.nms_iou)
        query = (indices % len(ids)).tolist()
        selected_boxes = boxes[indices // len(ids)].tolist()
        scores = values.tolist()
        verified = target["verified_category_ids"][level] if "verified_category_ids" in target else None
        detections = [
            dict(id=i, image_id=image_id, category_id=ids[q], bbox=box,
                 area=box[2] * box[3], score=score)
            for i, (q, box, score) in enumerate(zip(query, selected_boxes, scores), 1)
            if verified is None or ids[q] in verified
        ]
        active = {ann["category_id"] for ann in gt + detections}
        with redirect_stdout(StringIO()):
            evaluator = _ap50_evaluator(_coco(image_id, active, gt),
                                        _coco(image_id, active, detections))
            evaluator.evaluate()

        self._matches.executemany(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?)",
            ((level, int(row["category_id"]), image_id,
              np.asarray(row["dtScores"], dtype=np.float32).tobytes(),
              row["dtMatches"].astype(bool).tobytes(), row["dtIgnore"].tobytes(),
              row["gtIgnore"].astype(bool).tobytes())
             for row in evaluator.evalImgs if row is not None),
        )

    def _path_statistics(self, target, boxes, region, text):
        instances = [ann for ann in target["annotations"] if not ann["iscrowd"]
                     and ann["area"] > 0 and min(ann["bbox"][2:]) > 0]
        if not instances or not len(boxes):
            return len(instances), [], 0.

        gt = boxes.new_tensor([ann["bbox"] for ann in instances])
        start = torch.maximum(gt[:, None, :2], boxes[None, :, :2])
        end = torch.minimum((gt[:, :2] + gt[:, 2:])[:, None],
                            (boxes[:, :2] + boxes[:, 2:])[None])
        intersection = (end - start).clamp_min(0).prod(dim=-1)
        union = gt[:, 2:].prod(dim=-1)[:, None] + boxes[:, 2:].prod(dim=-1) - intersection
        iou, patch = (intersection / union).max(dim=1)
        matched = (iou >= 0.5).nonzero().flatten()
        if not matched.numel():
            return len(instances), [], 0.

        paths = [instances[i]["path"] for i in matched.tolist()]
        z = region[patch[matched]].float()
        cosines = []
        for depth, level in enumerate(self.categories):
            columns = [self._columns[level][path[depth]] for path in paths]
            embedding = text[level][columns].to(device=z.device, dtype=z.dtype)
            cosines.append(F.cosine_similarity(z, embedding, dim=-1))
        scores = torch.stack(cosines, dim=1)
        # torch.argmax returns the first maximum, resolving ties toward the root.
        chosen = scores.argmax(dim=1).tolist()
        weights = torch.linspace(0, 1, len(self.categories), device=z.device)
        depth_sum = (scores.softmax(dim=1) @ weights).double().sum().item()
        return len(instances), chosen, depth_sum

    @torch.no_grad()
    def update(self, targets, boxes, region, logits, text):
        statistics = []
        with self._matches:
            for b, target in enumerate(targets):
                image_id = self._matches.execute(
                    "INSERT INTO images(source_id) VALUES (?)", (target["image_id"],)
                ).lastrowid
                raw, coco_boxes = _original_xywh(boxes[b], target)
                statistics.append(self._path_statistics(target, raw, region[b], text))
                for depth, level in enumerate(self.categories):
                    self._record_ap(image_id, target, level, depth, coco_boxes, logits[level][b])
        for valid, chosen, depth_sum in statistics:
            self._valid_gt += valid
            self._selected += np.bincount(chosen, minlength=len(self.categories))
            self._depth_sum += depth_sum

    def _category_ap(self, level, category):
        # COCO sorts equal scores stably after concatenating by increasing
        # image ID. Preserve that order even when callers shuffle batches.
        rows = self._matches.execute(
            "SELECT image, scores, matched, ignored, gt_ignored FROM matches "
            "JOIN images ON images.id = matches.image "
            "WHERE level = ? AND category = ? ORDER BY images.source_id", (level, category)
        )
        evaluator = _ap50_evaluator()
        evaluator.params.catIds = [category]
        evaluator.evalImgs = []
        for image_id, scores, matched, ignored, gt_ignored in rows:
            evaluator.params.imgIds.append(image_id)
            evaluator.evalImgs.append({
                "dtScores": np.frombuffer(scores, dtype=np.float32),
                "dtMatches": np.frombuffer(matched, dtype=bool)[None],
                "dtIgnore": np.frombuffer(ignored, dtype=bool)[None],
                "gtIgnore": np.frombuffer(gt_ignored, dtype=bool),
            })
        if not evaluator.evalImgs:
            return None
        evaluator._paramsEval = evaluator.params
        with redirect_stdout(StringIO()):
            evaluator.accumulate()
        precision = evaluator.eval["precision"]
        valid = precision[precision >= 0]
        return float(valid.mean()) if valid.size else None

    def path_summary(self):
        """Summarize running GT statistics without accumulating COCO AP."""
        matched = int(self._selected.sum())
        return {
            "selectivity": {level: int(count) / matched if matched else None
                            for level, count in zip(self.categories, self._selected)},
            "semantic_depth": self._depth_sum / matched if matched else None,
            "matched_gt": matched,
            "valid_gt": self._valid_gt,
            "match_rate": matched / self._valid_gt if self._valid_gt else None,
        }

    def finish_shard(self):
        """Persist the remaining GT-path counters alongside the per-image COCO matches."""
        with self._matches:
            self._matches.execute("CREATE TABLE path_counts (valid_gt INTEGER, selected TEXT, depth_sum REAL)")
            self._matches.execute("INSERT INTO path_counts VALUES (?, ?, ?)",
                                  (self._valid_gt, json.dumps(self._selected.tolist()), self._depth_sum))
        self._matches.close()

    def _merge_shard(self, path):
        db = self._matches
        db.execute("ATTACH DATABASE ? AS shard", (str(path),))
        try:
            valid, selected, depth = db.execute("SELECT * FROM shard.path_counts").fetchone()
            # Local integer IDs restart in each shard. Preserve the source IDs used to
            # order tied detections and let their UNIQUE constraint reject overlap.
            offset, = db.execute("SELECT COALESCE(MAX(id), 0) FROM main.images").fetchone()
            with db:
                db.execute("INSERT INTO main.images SELECT id + ?, source_id FROM shard.images", (offset,))
                db.execute("INSERT INTO main.matches SELECT level, category, image + ?, "
                           "scores, matched, ignored, gt_ignored FROM shard.matches", (offset,))
            self._valid_gt += valid
            self._selected += json.loads(selected)
            self._depth_sum += depth
        finally:
            db.execute("DETACH DATABASE shard")

    @classmethod
    def compute_shards(cls, categories, paths):
        """Reconstruct one readout and rank all detections globally before computing AP."""
        metric = cls(categories)
        try:
            for path in paths:
                metric._merge_shard(path)
            return metric.compute()
        finally:
            metric._matches.close()

    def compute(self):
        ap = {}
        for level, ids in self.categories.items():
            results = [self._category_ap(level, category) for category in ids]
            valid = [v for v in results if v is not None]
            ap[level] = sum(valid) / len(valid) if valid else None
        return {"mAP50": ap, **self.path_summary()}
