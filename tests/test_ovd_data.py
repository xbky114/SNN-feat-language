import json

import pytest
import torch
from PIL import Image

import dataloader


class GeometricPreprocess:
    size = 8

    def resized_size(self, width, height):
        return self.size, round(self.size * height / width)

    def __call__(self, image):
        assert image.mode == "RGB"
        return torch.tensor(image.getpixel((0, 0)))


def write_release(root, name, hierarchy):
    """Use the directory layout and category/parent records from SHiNe."""
    annotation_dir = root / "annotations"
    annotation_dir.mkdir()
    hierarchy_path = root / f"{name}_hierarchy_tree.json"
    hierarchy_path.write_text(json.dumps(hierarchy))
    if name == "fsod":
        image_root = root / "images"
        image_root.mkdir()
        annotation_name = "fsod_test_fixed_l3.json"
    else:
        image_root = root
        annotation_name = "inat_val_test_l6.json"
    Image.new("RGB", (8, 5), (1, 2, 3)).save(image_root / "test.png")
    leaf = f"l{len(hierarchy)}"
    records = hierarchy[leaf]["categories"]
    annotations = [
        {"id": 10 + i, "image_id": 90, "bbox": [i, 0, 4, 3], "area": 11,
         "iscrowd": i % 2, "category_id": record["id"]}
        for i, record in enumerate(records)
    ]
    (annotation_dir / annotation_name).write_text(json.dumps({
        "images": [{"id": 90, "width": 8, "height": 5, "file_name": "test.png"}],
        "annotations": annotations,
        "categories": records,
    }))
    return hierarchy_path


@pytest.fixture
def fsod_tree():
    return {
        "l1": {"categories": [{"id": 8, "name": "food"}], "parents": {}},
        "l2": {"categories": [{"id": 9, "name": "fruit"}], "parents": {"9": [8]}},
        "l3": {"categories": [{"id": 6, "name": "pear"}, {"id": 2, "name": "watermelon"}],
               "parents": {"6": [9, 8], "2": [9, 8]}},
    }


def test_fsod_keeps_two_instances_their_paths_and_original_geometry(tmp_path, fsod_tree):
    hierarchy_path = write_release(tmp_path, "fsod", fsod_tree)
    loader = dataloader.build_dataloader(
        "fsod", tmp_path, GeometricPreprocess(), 2, 0, hierarchy_file=hierarchy_path
    )
    assert list(loader.dataset.categories) == ["l1", "l2", "l3"]
    assert list(loader.dataset.categories["l3"].items()) == [(2, "watermelon"), (6, "pear")]
    batch = next(iter(loader))
    assert batch["image"].tolist() == [[1, 2, 3]]
    target, = batch["targets"]
    assert (target["image_id"], target["width"], target["height"]) == (90, 8, 5)
    assert (target["resized_size"], target["input_size"]) == ((8, 5), 8)
    first, second = target["annotations"]
    assert (first["id"], first["path"], first["bbox"]) == (10, (8, 9, 6), [0, 0, 4, 3])
    assert (second["id"], second["path"], second["bbox"]) == (11, (8, 9, 2), [1, 0, 4, 3])
    assert (second["area"], second["iscrowd"]) == (11, 1)


def test_inatloc_reads_combined_split_and_all_six_taxonomy_levels(tmp_path):
    names = ["Chordata", "Aves", "Passeriformes", "Corvidae", "Corvus", "Corvus corax"]
    levels = {
        f"l{i}": {"categories": [{"id": i + 10, "name": name}],
                  "parents": {str(i + 10): list(range(i + 9, 10, -1))} if i > 1 else {}}
        for i, name in enumerate(names, start=1)
    }
    hierarchy_path = write_release(tmp_path, "inat", dict(reversed(levels.items())))
    loader = dataloader.build_dataloader(
        "inatloc", tmp_path, GeometricPreprocess(), 1, 0, hierarchy_file=hierarchy_path
    )
    assert [list(names.values()) for names in loader.dataset.categories.values()] == [
        ["Chordata"], ["Aves"], ["Passeriformes"], ["Corvidae"], ["Corvus"], ["Corvus corax"]
    ]
    target, = next(iter(loader))["targets"]
    assert target["annotations"][0]["path"] == (11, 12, 13, 14, 15, 16)


def test_calibration_reads_only_images_from_selected_directory(tmp_path):
    for dataset, color in [("fsod", 7), ("inatloc", 99)]:
        folder = tmp_path / dataset / "nested"
        folder.mkdir(parents=True)
        Image.new("L", (8, 5), color).save(folder / "calibrate.PNG")
        (folder / "readme.txt").write_text("Unlabeled calibration image.")
    for dataset, color in [("fsod", 7), ("inatloc", 99)]:
        loader = dataloader.build_calibration_loader(tmp_path / dataset, GeometricPreprocess(), 2, 0)
        assert next(iter(loader))["image"].tolist() == [[color, color, color]]


def test_original_fsod_images_can_use_test_boxes_bundled_with_shine(tmp_path, fsod_tree):
    hierarchy_path = write_release(tmp_path, "fsod", fsod_tree)
    release_file = tmp_path / "annotations" / "fsod_test_fixed_l3.json"
    release_file.rename(hierarchy_path.with_name("fsod_anno_fixed_l3.json"))
    loader = dataloader.build_dataloader(
        "fsod", tmp_path, GeometricPreprocess(), 1, 0, hierarchy_file=hierarchy_path
    )
    target, = next(iter(loader))["targets"]
    assert [a["path"] for a in target["annotations"]] == [(8, 9, 6), (8, 9, 2)]
