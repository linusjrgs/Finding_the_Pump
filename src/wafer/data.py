"""Loading the prepared data and turning wafer maps into network input."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config


def load_prepared():
    """X: (N, 64, 64) uint8 with 0 = no die, 1 = good die, 2 = bad die. meta: one row per wafer."""
    X = np.load(config.X_FILE, mmap_mode="r")
    meta = pd.read_pickle(config.META_FILE)
    return X, meta


def resize_nn(wafer_map, size=64):
    """Nearest-neighbour resize, so every die stays 0, 1 or 2."""
    h, w = wafer_map.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return wafer_map[np.ix_(rows, cols)]


def to_channels(maps):
    """(..., 64, 64) map -> (..., 2, 64, 64) float32: channel 0 = wafer mask, channel 1 = bad dies."""
    maps = np.asarray(maps)
    return np.stack([maps > 0, maps == 2], axis=-3).astype(np.float32)


def to_tensor(X, idx, device=config.DEVICE):
    """Batch of wafers by index, ready for the networks."""
    return torch.from_numpy(to_channels(np.asarray(X[idx]))).to(device)


def select(meta, split, classes):
    """Row indices of one split, limited to the given labels."""
    sel = (meta["split"] == split) & meta["label"].isin(classes)
    return meta.index[sel].to_numpy()


def random_rot_flip(x):
    """Random 0/90/180/270 degree rotation and horizontal flip of one (C, H, W) array."""
    x = np.rot90(x, k=np.random.randint(4), axes=(1, 2))
    if np.random.rand() < 0.5:
        x = x[:, :, ::-1]
    return x


class WaferDataset(Dataset):
    """Returns x, or (x, class id) when a class list is given."""

    def __init__(self, X, meta, idx, classes=None, augment=False):
        self.X, self.idx, self.augment = X, idx, augment
        self.y = None
        if classes is not None:
            class_id = {c: i for i, c in enumerate(classes)}
            self.y = meta.loc[idx, "label"].map(class_id).to_numpy()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = to_channels(self.X[self.idx[i]])
        if self.augment:
            x = random_rot_flip(x)
        x = torch.from_numpy(x.copy())
        return x if self.y is None else (x, self.y[i])


class BalancedSampler:
    """Every batch holds k wafers of each class, so rare patterns are seen as often as 'none'."""

    def __init__(self, labels, k=16, n_batches=300):
        self.by_class = [np.where(labels == c)[0] for c in np.unique(labels)]
        self.k, self.n_batches = k, n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for idx in self.by_class:
                batch.extend(np.random.choice(idx, self.k, replace=len(idx) < self.k))
            yield batch

    def __len__(self):
        return self.n_batches
