import numpy as np
import torch
from torch.utils.data import Dataset

from sonar_segmentation.datasets.geometry import SOIL_IDS, restored_first_return_columns, soil_target


UNKNOWN = -1
DEFAULT_WINDOW_PIXELS = 7
CAMERA_MODES = ("intensity", "camera_hint")


def validate_window(window_pixels):
    if (
        isinstance(window_pixels, bool)
        or not isinstance(window_pixels, (int, np.integer))
        or window_pixels <= 0
    ):
        raise ValueError("window_pixels must be a positive integer.")


def labels_at_first_return(labels, columns, window_pixels=DEFAULT_WINDOW_PIXELS):
    """Vote within a row's outward window, including the first-return pixel.

    For fractional coordinates the first sample is floor(PORT) or ceil(STBD).
    A window is clipped at the outer edge, without extending to another row.
    """
    validate_window(window_pixels)
    height, width = labels.shape
    half = width // 2
    if width < 2 or width % 2:
        raise ValueError("Expected an image with two equally wide sides.")
    if columns.shape != (height, 2) or not np.isfinite(columns).all():
        raise ValueError("Expected two finite restored first-return columns per row.")
    port_start = np.floor(columns[:, 0]).astype(np.intp)
    stbd_start = np.ceil(columns[:, 1]).astype(np.intp)
    if ((port_start < 0) | (port_start >= half) | (stbd_start < half) | (stbd_start >= width)).any():
        raise ValueError("Expected first-return columns inside their respective sides.")

    rows = np.arange(height)[:, None]
    offsets = np.arange(min(window_pixels, half))
    hints = []
    for positions in (port_start[:, None] - offsets, stbd_start[:, None] + offsets):
        in_bounds = (positions >= 0) & (positions < width)
        window = labels[rows, np.clip(positions, 0, width - 1)]
        votes = np.column_stack([np.count_nonzero((window == class_id) & in_bounds, axis=1)
                                 for class_id in SOIL_IDS])
        # argmax takes the first maximum, so the smaller source ID wins ties.
        winner = np.asarray(SOIL_IDS, dtype=np.int8)[votes.argmax(axis=1)]
        winner[votes.max(axis=1) == 0] = UNKNOWN
        hints.append(winner)
    return tuple(hints)


def extract_camera_labels(labels, image_name, window_pixels=DEFAULT_WINDOW_PIXELS):
    columns = restored_first_return_columns(labels, image_name)
    return labels_at_first_return(labels, columns, window_pixels)


class CameraHintDataset(Dataset):
    """Expose intensity alone or intensity plus four row-wise soil hint channels."""

    def __init__(self, base, mode="intensity", window_pixels=DEFAULT_WINDOW_PIXELS):
        if mode not in CAMERA_MODES:
            raise ValueError(f"Unknown camera Dataset mode: {mode!r}")
        validate_window(window_pixels)
        self.base = base
        self.mode = mode
        self._labels = {}
        if mode == "camera_hint":
            for name in dict.fromkeys(base.patch_metadata(index)["image_name"] for index in range(len(base))):
                vectors = extract_camera_labels(base.image_labels(name), name, window_pixels)
                for vector in vectors:
                    vector.setflags(write=False)
                self._labels[name] = vectors

    def __len__(self):
        return len(self.base)

    def image_hints(self, image_name):
        """Return the read-only, full-image PORT and STBD label vectors."""
        return self._labels[image_name]

    def patch_hints(self, index):
        record = self.base.patch_metadata(index)
        start, end = record["y_start"], record["y_end"]
        port, starboard = self.image_hints(record["image_name"])
        return port[start:end], starboard[start:end]

    def __getitem__(self, index):
        image, labels = self.base[index]
        if self.mode == "camera_hint":
            port, starboard = self.patch_hints(index)
            height, width = labels.shape
            inputs = image.new_empty((1 + len(SOIL_IDS), height, width))
            inputs[:1] = image
            class_ids = np.asarray(SOIL_IDS)[:, None]
            inputs[1:, :, :width // 2] = torch.from_numpy(class_ids == port)[..., None]
            inputs[1:, :, width // 2:] = torch.from_numpy(class_ids == starboard)[..., None]
            image = inputs
        return image, soil_target(labels)
