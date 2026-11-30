import json

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import CLIPTokenizer, OwlViTConfig, OwlViTForObjectDetection

from detectors import get_detector


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("owlvit")
    config = OwlViTConfig(
        vision_config=dict(image_size=32, patch_size=16, hidden_size=16,
                           intermediate_size=32, num_hidden_layers=2, num_attention_heads=4),
        text_config=dict(vocab_size=12, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=6),
        projection_dim=8,
    )
    torch.manual_seed(83)
    reference = OwlViTForObjectDetection(config).eval()
    reference.save_pretrained(path)
    vocab = {"a</w>": 2, "x</w>": 3, "y</w>": 4, "<|startoftext|>": 10, "<|endoftext|>": 11}
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(path / "vocab.json"), str(path / "merges.txt"))
    tokenizer.save_pretrained(path)
    return reference, tokenizer, path


@torch.no_grad()
def test_detector_reproduces_reference_per_patch(checkpoint):
    reference, tokenizer, path = checkpoint
    detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    image = Image.fromarray(np.random.default_rng(12).integers(0, 256, (20, 32, 3), dtype=np.uint8))
    pixels = torch.stack([detector.preprocess(image), detector.preprocess(image.rotate(180))])
    queries = ["a x", "a y"]
    encoded = tokenizer(queries * 2, padding=True, return_tensors="pt")
    expected = reference(pixel_values=pixels, **encoded)
    dense, = detector.visual_steps(pixels)
    boxes, regions, logits = detector.predict(dense, detector.encode_text(queries))
    torch.testing.assert_close(regions, expected.class_embeds, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(logits, expected.logits, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(boxes, expected.pred_boxes, atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_converted_dense_tokens_can_run_unchanged_detection_heads(checkpoint, tmp_path):
    from to_snn.ECMT.config import ECMTConversionParams
    from to_snn.ECMT.converter import convert
    from to_snn.prototype import SNNArtifact

    _, _, path = checkpoint
    detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    pixels = torch.randn(2, 3, 32, 32)
    text = detector.encode_text(["a x", "a y"])
    ann = detector.predict(detector.visual(pixels), text)
    params = ECMTConversionParams(fused=False)
    artifact, _ = convert(detector.visual, detector.conversion_plan(), params, [pixels])
    artifact.save(tmp_path / "visual.pt")
    restored = SNNArtifact.load(tmp_path / "visual.pt")

    for _ in range(2):
        expected = detector.predict(artifact(pixels), text)
        actual = detector.predict(restored(pixels), text)
        for old, new, baseline in zip(expected, actual, ann):
            assert new.shape == baseline.shape
            assert torch.isfinite(new).all()
            torch.testing.assert_close(new, old)
    for before, after in zip(ann, detector.predict(detector.visual(pixels), text)):
        torch.testing.assert_close(before, after)


@torch.no_grad()
def test_released_checkpoint_matches_scenic_on_non_square_image():
    """Reference from Scenic 77d19427, release 4b420deb, row-major patch 1137."""
    import os

    path = os.environ.get("OVD_B16_CHECKPOINT")
    if not path:
        pytest.skip("Set OVD_B16_CHECKPOINT to the released OWL-ViT B/16 checkpoint directory")
    detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    x, y = np.meshgrid(np.arange(128), np.arange(96))
    rgb = np.stack([2 * x, 2 * y + 16, 2 * (x ^ y)], axis=-1).astype(np.uint8)
    pixels = detector.preprocess(Image.fromarray(rgb))
    text = detector.encode_text(["a bird", "a cat", "a tree"])
    boxes, regions, logits = detector.predict(detector.visual(pixels[None]), text)
    box = boxes[0, 1137]
    corners = torch.cat((box[:2] - box[2:] / 2, box[:2] + box[2:] / 2)) * 128
    torch.testing.assert_close(corners, torch.tensor([53.899643, 19.476326, 125.02229, 67.38554]),
                               atol=0.002, rtol=0)
    torch.testing.assert_close(regions[0, 1137, :4], torch.tensor([.00271265, -.03441028, .03645095, -.05869104]),
                               atol=2e-6, rtol=0)
    torch.testing.assert_close(logits[0, 1137], torch.tensor([-12.584987, -11.931385, -12.739326]),
                               atol=1e-4, rtol=0)

    # Two iNatLoc leaves in the same genus. Both full paths exceed 16 tokens.
    ancestors = (", which is a Lepomis, which is a Centrarchidae, which is a Perciformes"
                 ", which is a Actinopterygii, which is a Chordata")
    leaves = detector.encode_text(["a Lepomis cyanellus" + ancestors, "a Lepomis macrochirus" + ancestors])
    assert torch.cosine_similarity(leaves[:1], leaves[1:]).item() < 0.99


@torch.no_grad()
def test_long_queries_pool_at_eos_after_truncation(checkpoint):
    reference, tokenizer, path = checkpoint
    detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    queries = ["a x a x a y a x", "a y a y a x a y"]
    encoded = tokenizer(queries, truncation=True, max_length=6, return_tensors="pt")
    expected = reference.owlvit.get_text_features(**encoded)
    actual = detector.encode_text(queries)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual[0], actual[1])


@torch.no_grad()
def test_saved_conversion_pairs_only_with_its_source_checkpoint(checkpoint, tmp_path):
    import shutil

    from detector_with_snn_visual import DetectorWithSNNVisual
    from to_snn import convert_visual, load_artifact
    from to_snn.ECMT.config import ECMTConversionParams
    from to_snn.coding import rate_coding

    _, _, path = checkpoint
    model = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    artifact, _ = convert_visual(model, "ECMT", ECMTConversionParams(fused=False),
                                 [torch.randn(1, 3, 32, 32)])
    artifact.save(tmp_path / "visual.pt")
    visual = load_artifact(tmp_path / "visual.pt")
    relocated = shutil.copytree(path, tmp_path / "relocated")

    def pair_with_relocated_checkpoint():
        detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=relocated)
        return DetectorWithSNNVisual(detector, visual, rate_coding)

    pair_with_relocated_checkpoint()
    # Even when all tensor shapes and weights match, BPE rules can differ.
    with (relocated / "merges.txt").open("a") as stream:
        stream.write("x y</w>\n")
    with pytest.raises(ValueError, match="checkpoint"):
        pair_with_relocated_checkpoint()
    shutil.copy(path / "merges.txt", relocated / "merges.txt")

    changed = OwlViTForObjectDetection.from_pretrained(relocated)
    changed.box_head.dense0.weight[0, 0] += 1.
    changed.save_pretrained(relocated)
    with pytest.raises(ValueError, match="checkpoint"):
        pair_with_relocated_checkpoint()


def test_convert_visual_preserves_artifact_only_return(checkpoint, monkeypatch):
    from to_snn import ECMT, SNNArtifact, convert_visual

    _, _, path = checkpoint
    detector = get_detector("owlvit-base-patch16", "cpu", checkpoint=path)
    artifact = SNNArtifact(torch.nn.Identity())
    monkeypatch.setattr(ECMT, "convert", lambda *args, **kwargs: artifact)
    assert convert_visual(detector, "ECMT", None, []) is artifact
    assert artifact.metadata["checkpoint_sha256"] == detector.checkpoint_fingerprint()
