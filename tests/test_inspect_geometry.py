import json

import numpy as np
from PIL import Image

from scripts.inspect_geometry import audit_rows


def test_audit_saves_group_images_and_explains_rejected_sides(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    masks = tmp_path / "mask"
    for class_id in range(5):
        (masks / str(class_id)).mkdir(parents=True)

    clean = np.zeros((46, 16), dtype=np.uint8)
    clean[:, 6:10] = 255
    problem = clean.copy()
    problem[15, 7] = 0           # PORT center pixel missing; STBD still valid.
    problem[16, 11:13] = 255    # One-pixel break from the central zone on STBD.
    problem[20, 13:15] = 255    # Detached island farther from the first return.
    problem[20, :8] = 255       # PORT has no bottom return.
    problem[21, 15] = 255      # Isolated blind pixel does not invalidate the row.
    for name, blind in (("01.png", problem), ("03.png", clean)):
        Image.fromarray(clean).save(images / name)
        for class_id in range(5):
            Image.fromarray(blind if class_id == 0 else np.zeros_like(blind)).save(
                masks / str(class_id) / name
            )

    output = tmp_path / "diagnostics"
    assert audit_rows(images, masks, ["01.png", "03.png"], 16, output) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["ambiguous_rows"] == 3
    assert summary["restored_rows"] == 3
    assert summary["remaining_errors"] == 0
    assert summary["max_interpolated_gap"] == 1
    assert summary["images"]["03.png"]["groups"] == []
    result = summary["images"]["01.png"]
    assert result["suspected_reasons_by_side"] == {
        "missing_center_pixel": 1, "possible_central_gap": 1,
        "possible_extra_blind_island": 1, "no_bottom_return": 1,
    }
    assert [(group["row_start"], group["row_end_exclusive"]) for group in result["groups"]] == [(15, 17), (20, 21)]
    assert result["groups"][0]["context_start"] == 5
    assert result["groups"][0]["context_end_exclusive"] == 28
    assert result["groups"][0]["rows"][0] == {
        "row": 15, "suspected_reasons": {"PORT": "missing_center_pixel"}, "interpolated_columns": {"PORT": 5.0},
    }
    assert len(list(output.glob("*.png"))) == 2
    for group in result["groups"]:
        with Image.open(output / group["image"]) as figure:
            assert figure.format == "PNG"
            figure.verify()
