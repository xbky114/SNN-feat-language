from types import SimpleNamespace

import pytest
import torch

import prompt


@pytest.fixture
def taxonomy():
    return SimpleNamespace(
        categories={"l1": {8: "food"}, "l2": {9: "fruit"},
                    "l3": {2: "watermelon", 6: "pear"}},
        parent={"l1": {}, "l2": {9: 8}, "l3": {2: 9, 6: 9}},
        paths={2: (8, 9, 2), 6: (8, 9, 6)},
    )


class TextEncoder:
    """Known external text projections with deliberately different lengths."""

    def __init__(self, features):
        self.features = features
        self.sentences = []

    def encode_text(self, sentences):
        self.sentences.extend(sentences)
        return torch.tensor([self.features[text] for text in sentences], dtype=torch.float32)


def test_basic_prompts_follow_category_order_with_one_unit_vector_per_class(taxonomy):
    encoder = TextEncoder({"a food": [3, 4], "a fruit": [0, 3],
                           "a watermelon": [2, 0], "a pear": [0, 1]})
    vectors = prompt.encode_prompts(encoder, taxonomy, "basic")
    assert list(vectors) == ["l1", "l2", "l3"]
    torch.testing.assert_close(vectors["l1"], torch.tensor([[0.6, 0.8]]))
    torch.testing.assert_close(vectors["l2"], torch.tensor([[0., 1.]]))
    torch.testing.assert_close(vectors["l3"], torch.eye(2))


def test_shine_averages_raw_full_path_vectors_of_all_descendant_leaves(taxonomy):
    encoder = TextEncoder({"a watermelon, which is a fruit, which is a food": [3, 0],
                           "a pear, which is a fruit, which is a food": [0, 4]})
    vectors = prompt.encode_prompts(encoder, taxonomy, "shine")
    torch.testing.assert_close(vectors["l1"], torch.tensor([[0.6, 0.8]]))
    torch.testing.assert_close(vectors["l2"], torch.tensor([[0.6, 0.8]]))
    torch.testing.assert_close(vectors["l3"], torch.eye(2))


def test_children_names_only_immediate_children_and_normalizes_each_sentence(taxonomy):
    encoder = TextEncoder({"a food, specifically fruit": [2, 0],
                           "a fruit, specifically watermelon": [3, 0],
                           "a fruit, specifically pear": [0, 4],
                           "a watermelon": [2, 0], "a pear": [0, 1]})
    vectors = prompt.encode_prompts(encoder, taxonomy, "children")
    torch.testing.assert_close(vectors["l1"], torch.tensor([[1., 0.]]))
    torch.testing.assert_close(vectors["l2"], torch.tensor([[0.7071068, 0.7071068]]))
    torch.testing.assert_close(vectors["l3"], torch.eye(2))
