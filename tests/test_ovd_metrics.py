import pytest
import torch

from detection_metrics import DetectionMetrics


def target(image_id, annotations):
    return {
        "image_id": image_id,
        "width": 200,
        "height": 100,
        "annotations": [
            dict(id=i + 1, bbox=box, area=box[2] * box[3], iscrowd=0, path=path)
            for i, (box, path) in enumerate(annotations)
        ],
    }


def test_map_ranks_all_box_class_pairs_together():
    metrics = DetectionMetrics({"fine": {72: "first", 23: "second", 14: "third"}})
    annotations = [
        ([0, 0, 50, 50], [72]),
        ([0, 0, 50, 50], [23]),
        ([100, 50, 50, 50], [14]),
    ]
    boxes = torch.tensor([[[0.125, 0.125, 0.25, 0.25],
                           [0.625, 0.375, 0.25, 0.25]]
                          + [[0.8, 0.1, 0.1, 0.1]] * 149])
    logits = torch.full((1, 151, 3), -9.0)
    logits[0, 0, :2] = 5
    logits[0, 2:, :2] = 3
    logits[0, 1, 2] = 2
    metrics.update([target(10, annotations)], boxes, torch.ones(1, 151, 2),
                   {"fine": logits}, {"fine": torch.ones(3, 2)})
    assert metrics.compute()["mAP50"]["fine"] == pytest.approx(2 / 3)


def test_path_metrics_use_all_raw_boxes_and_count_matched_instances_equally():
    categories = {"coarse": {8: "animal"}, "middle": {6: "cat"},
                  "fine": {11: "cheetah", 19: "tiger"}}
    metrics = DetectionMetrics(categories)
    annotations = [
        ([0, 0, 50, 50], [8, 6, 11]), ([0, 0, 50, 50], [8, 6, 19]),
        ([150, 0, 50, 50], [8, 6, 11]),
    ]
    sample = target(25, annotations)
    # The last patch has IoU exactly 0.5 with both coincident GT boxes.
    boxes = torch.tensor([[[0.6, 0.4, 0.1, 0.1]] * 300 +
                          [[0.0625, 0.125, 0.125, 0.25]]])
    logits = {k: torch.ones(1, 301, len(v)) for k, v in categories.items()}
    for scores in logits.values():
        scores[:, -1] = -50
    regions = torch.tensor([[[0, 4]] * 300 + [[4, 0]]])
    text = {"coarse": torch.tensor([[0., 5]]), "middle": torch.tensor([[0., -2]]),
            "fine": torch.tensor([[9., 0], [0, -3]])}
    metrics.update([sample], boxes, regions, logits, text)
    result = metrics.compute()
    assert result["matched_gt"] == 2
    assert result["valid_gt"] == 3
    assert result["match_rate"] == pytest.approx(2 / 3)
    assert result["selectivity"] == {"coarse": 0.5, "middle": 0., "fine": 0.5}
    # Path cosine [0, 0, 1] gives depth 0.68209, [0, 0, 0] gives 0.5.
    assert result["semantic_depth"] == pytest.approx(0.591043831, abs=1e-6)
    assert result["mAP50"] == {"coarse": 0., "middle": 0., "fine": 0.}


def test_six_level_readouts_rematch_after_integer_resize():
    levels = ["phylum", "class", "order", "family", "genus", "species"]
    categories = {level: {i: level} for i, level in enumerate(levels)}
    sample = target(77, [([0, 50, 50, 50], list(range(6)))])
    # A width of 200 and height of 100 resized to fit a 3x3 square becomes
    # 3x2. Tensor coordinates for the upper/lower rows thus differ from 1/2.
    sample.update(input_size=3, resized_size=(3, 2))
    hit = [0.125, 0.5, 0.25, 1 / 3]
    miss = [0.75, 0.5, 0.25, 1 / 3]
    regions = torch.tensor([[[1., 0.], [-1., 0.]]])
    text = {level: torch.tensor([[0., 1.]]) for level in levels}
    text["class"] = torch.tensor([[1., 0.]])
    text["genus"] = torch.tensor([[-1., 0.]])
    scores = {level: torch.tensor([[[0.], [0.]]]) for level in levels}

    for first, second, preferred, depth in [
        (hit, miss, "class", 0.40049), (miss, hit, "genus", 0.59951),
        (miss, miss, None, None),
    ]:
        metrics = DetectionMetrics(categories)
        metrics.update([sample], torch.tensor([[first, second]]), regions, scores, text)
        result = metrics.compute()
        assert result["valid_gt"] == 1
        if preferred:
            assert result["matched_gt"] == 1
            assert result["selectivity"][preferred] == 1.
            assert result["semantic_depth"] == pytest.approx(depth, abs=1e-5)
        else:
            assert result["matched_gt"] == 0
            assert result["match_rate"] == 0.
            assert result["semantic_depth"] is None
            assert all(value is None for value in result["selectivity"].values())


def test_coco_clips_padded_height_but_semantic_matching_uses_raw_box():
    metrics = DetectionMetrics({"level": {3: "box"}})
    sample = target(2, [([0, 0, 50, 75], [3])])
    boxes = torch.tensor([[[0.125, 0.25, 0.25, 0.99]]])
    metrics.update([sample], boxes, torch.ones(1, 1, 2), {"level": torch.ones(1, 1, 1)},
                   {"level": torch.ones(1, 2)})
    result = metrics.compute()
    assert result["matched_gt"] == 0
    assert result["mAP50"]["level"] == pytest.approx(1.)


def test_retry_after_incomplete_level_keeps_each_instance_once():
    categories = {"coarse": {20: "coarse"}, "fine": {6: "fine"}}
    sample = target(85, [([0, 0, 50, 50], [20, 6])])
    boxes = torch.tensor([[[0.125, 0.125, 0.25, 0.25]]])
    region = torch.ones(1, 1, 2)
    text = {level: torch.ones(1, 2) for level in categories}
    logits = {level: torch.ones(1, 1, 1) for level in categories}
    metrics = DetectionMetrics(categories)
    with pytest.raises(KeyError):
        metrics.update([sample], boxes, region, {"coarse": logits["coarse"]}, text)
    metrics.update([sample], boxes, region, logits, text)
    result = metrics.compute()
    assert result["matched_gt"] == result["valid_gt"] == 1
    assert result["mAP50"] == pytest.approx({"coarse": 1., "fine": 1.})


def test_tied_detection_scores_preserve_patch_order_and_zero_annotation_id():
    metrics = DetectionMetrics({"l1": {0: "animal"}})
    sample = target(2019000000000, [([0, 0, 50, 50], [0])])
    sample["annotations"][0]["id"] = 0
    boxes = torch.tensor([[[0.125, 0.125, 0.25, 0.25]] + [[0.8, 0.2, 0.1, 0.1]] * 300])
    metrics.update([sample], boxes, torch.ones(1, 301, 2),
                   {"l1": torch.zeros(1, 301, 1)}, {"l1": torch.ones(1, 2)})
    assert metrics.compute()["mAP50"]["l1"] == pytest.approx(1.)


def test_distinct_string_image_ids_and_cross_image_ties():
    metrics = DetectionMetrics({"level": {2: "species"}})
    samples = [target("1", [([0, 0, 50, 50], [2])]), target("01", [])]
    boxes = torch.tensor([[[0.125, 0.125, 0.25, 0.25]]] * 2)
    metrics.update(samples, boxes, torch.ones(2, 1, 2),
                   {"level": torch.zeros(2, 1, 1)}, {"level": torch.ones(1, 2)})
    # In lexical image ID order, the false positive precedes the tied true positive.
    assert metrics.compute()["mAP50"]["level"] == pytest.approx(.5)


def test_coco_ap_honors_per_category_maxdets_and_crowd_flags():
    metrics = DetectionMetrics({"level": {3: "first", 6: "second"}})
    sample = target(28, [
        ([0, 0, 50, 50], [3]), ([0, 0, 50, 50], [6]),
        ([100, 0, 50, 50], [3]), ([100, 0, 50, 50], [6]),
    ])
    for ann in sample["annotations"][2:]:
        ann["iscrowd"] = 1
    boxes = torch.tensor([[[0.625, 0.125, 0.25, 0.25]] * 100 + [[0.125, 0.125, 0.25, 0.25]]])
    scores = torch.tensor([[[5., 6.]] + [[5., -3.]] * 99 + [[2., 4.]]])
    metrics.update([sample], boxes, torch.ones(1, 101, 2),
                   {"level": scores}, {"level": torch.ones(2, 2)})
    result = metrics.compute()
    # First class has a true positive at rank 101. Second has an ignored
    # crowd match at rank 1 followed by a true positive at rank 2.
    assert result["mAP50"]["level"] == pytest.approx(.5)
    assert result["valid_gt"] == result["matched_gt"] == 2


def test_odd_dimensions_use_scenic_unpad_for_ap_and_exact_inverse_for_raw_iou():
    metrics = DetectionMetrics({"level": {1: "object"}})
    sample = target(42, [([0, 0, 127, 63.5], [1])])
    sample.update(width=127, height=97, input_size=768, resized_size=(768, 586))
    boxes = torch.tensor([[[.5, .125, 1., .25]]])
    metrics.update([sample], boxes, torch.ones(1, 1, 2), {"level": torch.ones(1, 1, 1)},
                   {"level": torch.ones(1, 2)})
    result = metrics.compute()
    # Scenic format_predictions yields [0, 0, 126.999873, 31.749958],
    # just below IoU .50. Undoing the integer resize gives height 31.78157.
    assert result["mAP50"]["level"] == 0.
    assert result["matched_gt"] == 1
