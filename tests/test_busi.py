from collections import Counter
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.inspect_busi import audit_samples, check_unet, save_examples
from sonar_segmentation.datasets.busi import BUSISample, BUSISegmentationDataset, local_samples, prepare_pair, read_sample
from sonar_segmentation.datasets.busi_split import split_samples


def png(pixels):
    file = BytesIO()
    Image.fromarray(pixels).save(file, format="PNG")
    return file.getvalue()


def sample(sample_id, category, image, *masks):
    return BUSISample(sample_id, category, png(image), tuple(png(mask) for mask in masks))


def test_grayscale_letterbox_and_aligned_binary_mask():
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    rgb[:, :2, 0] = 255
    mask = np.zeros((2, 4), dtype=np.uint8)
    mask[:, :2] = 255

    image, target, padding = prepare_pair(Image.fromarray(rgb), mask, 8)

    assert image.shape == (1, 8, 8) and image.dtype == torch.float32
    assert target.shape == (8, 8) and target.dtype == torch.long
    assert 0 <= image.min() < image.max() <= 1
    assert image[0, 3, 0].item() == pytest.approx(76 / 255)
    assert padding == 0.5
    assert (image[:, :2] == 0).all() and (image[:, 6:] == 0).all()
    assert (target[:2] == 0).all() and (target[6:] == 0).all()
    assert (target[2:6, :4] == 1).all() and (target[:, 4:] == 0).all()
    assert set(target.unique().tolist()) == {0, 1}


def test_original_pairing_or_and_source_files_remain_unchanged(tmp_path):
    root = tmp_path / "Dataset_BUSI_with_GT"
    for category in ("benign", "malignant", "normal"):
        (root / category).mkdir(parents=True)
    mask = np.zeros((4, 6), dtype=np.uint8)
    lesion = mask.copy()
    lesion[0, 0] = 255
    second = mask.copy()
    second[-1, -1] = 1
    files = {
        "benign/benign (1).png": mask,
        "benign/benign (1)_mask.png": lesion,
        "benign/benign (1)_mask_1.png": second,
        "benign/benign (2).png": mask,
        "benign/benign (3)_mask.png": mask,
        "malignant/malignant (1).png": mask,
        "malignant/malignant (1)_mask.png": mask[:-1],
        "normal/normal (1).png": mask,
        "normal/normal (1)_mask.png": mask,
    }
    for name, pixels in files.items():
        (root / name).write_bytes(png(pixels))
    (root / "malignant/malignant (2).png").write_bytes(b"broken png")
    (root / "malignant/malignant (2)_mask.png").write_bytes(png(mask))
    before = {path: path.read_bytes() for path in root.rglob("*.png")}
    samples, issues = local_samples(tmp_path)
    assert [item.sample_id for item in samples] == ["benign/1", "malignant/1", "malignant/2", "normal/1"]
    _, combined, info, _ = read_sample(samples[0])
    assert combined.sum() == 2 and info["mask_values"] == [0, 1, 255]

    valid, report = audit_samples(samples, issues, {"type": "original_local"})
    assert report["valid_pairs"] == 2 and report["discovered_pairs"] == 4
    assert report["empty_masks"] == ["normal/1"]
    assert report["multiple_mask_samples"] == ["benign/1"]
    assert len(report["issues"]) == 4
    assert report["samples_with_patient_id"] == 0
    assert report["exact_duplicates"] == [["benign/1", "normal/1"]]
    image, target = BUSISegmentationDataset(valid, target_size=12)[1]
    assert image.shape == (1, 12, 12) and not target.any()
    assert before == {path: path.read_bytes() for path in root.rglob("*.png")}


def test_near_duplicate_candidate_and_nonbinary_mask_detection():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    valid = np.zeros_like(image)
    invalid = valid.copy()
    invalid[3, 4] = 12
    _, report = audit_samples([
        sample("a", "normal", image, valid),
        sample("b", "benign", image + 1, valid),
        sample("c", "benign", image, invalid),
    ], [], {})
    assert report["near_duplicate_candidates"][0]["ids"] == ["a", "b"]
    assert report["issues"] == [{"id": "c", "reason": "non-binary mask values: [0, 12]"}]


def test_split_is_deterministic_disjoint_and_groups_duplicates_and_patients():
    pixels = np.zeros((2, 2), dtype=np.uint8)
    originals = [sample(str(index), ("benign", "malignant", "normal")[index % 3], pixels, pixels)
                 for index in range(90)]
    originals[0] = replace(originals[0], patient_id="verified")
    originals[1] = replace(originals[1], patient_id="verified")
    hashes = {item.sample_id: item.sample_id for item in originals}
    hashes["2"] = hashes["1"]
    split = split_samples(originals, hashes)
    assert split == split_samples(reversed(originals), hashes)
    assert 60 <= len(split["train"]) <= 67
    assert all(len(ids) >= 10 for ids in split.values())
    location = {}
    for partition, ids in split.items():
        assert not set(location).intersection(ids)
        location.update(dict.fromkeys(ids, partition))
        counts = Counter(originals[int(key)].category for key in ids)
        assert set(counts) == {"benign", "malignant", "normal"}
    assert len(location) == 90
    assert location["0"] == location["1"] == location["2"]


def test_unet16_loader_and_diagnostic_figure(tmp_path):
    image = np.arange(32, dtype=np.uint8).reshape(4, 8)
    mask = np.uint8(image > 8)
    samples = [sample("normal/1", "normal", image, np.zeros_like(mask)),
               sample("benign/1", "benign", image.T, mask.T)]
    result = check_unet(BUSISegmentationDataset(samples))
    assert result["image_shape"] == [2, 1, 256, 256]
    assert result["single_logits_shape"] == [1, 2, 256, 256]
    assert result["backward_finite"] and np.isfinite(result["loss"])
    output = tmp_path / "busi_examples.png"
    save_examples(samples, output)
    with Image.open(output) as figure:
        figure.verify()


def test_mirror_resolves_revision_and_reads_declared_category(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from sonar_segmentation.datasets.busi import mirror_samples

    calls = []
    data = png(np.zeros((2, 4), dtype=np.uint8))

    class Label:
        def int2str(self, value):
            assert value == 0
            return "normal"

    class Table(list):
        column_names = ["image", "mask", "label", "patient_id"]
        features = {"label": Label()}

        def cast_column(self, name, feature):
            assert not feature.decode
            calls.append(name)
            return self

    table = Table([{"image": {"bytes": data}, "mask": {"bytes": data}, "label": 0, "patient_id": "known"}])

    def dataset_info(repo, *, revision):
        assert (repo, revision) == ("MedOtter/BUSI", "main")
        return SimpleNamespace(sha="commit-sha", card_data=SimpleNamespace(to_dict=lambda: {"license": "declared"}))

    def load_dataset(repo, *, revision, cache_dir):
        assert (repo, revision, cache_dir) == ("MedOtter/BUSI", "commit-sha", str(tmp_path))
        return {"train": table}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        ClassLabel=Label, Image=lambda decode: SimpleNamespace(decode=decode), load_dataset=load_dataset,
    ))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: SimpleNamespace(dataset_info=dataset_info)))

    samples, issues, source = mirror_samples("main", tmp_path)

    assert not issues and calls == ["image", "mask"]
    assert samples[0].category == "normal" and samples[0].patient_id == "known"
    assert source["revision"] == "commit-sha" and source["mirror_license"] == "declared"
