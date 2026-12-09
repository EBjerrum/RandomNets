import numpy as np
import torch
from torch.utils.data import Dataset


class FpsDataset(Dataset):
    def __init__(
        self,
        data,
        target_column="pXC50",
        feature_column="fps",
        sample_mask_column="sample_mask",
        invert_mask=False,
    ):
        self.data = data
        self.target_column = target_column
        self.feature_column = feature_column
        self.sample_mask_column = sample_mask_column
        self.invert_mask = invert_mask
        self._max_n = np.max(np.stack(self.data.sample_mask.values)) + 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        fp1 = torch.tensor(self.data[self.feature_column].iloc[idx], dtype=torch.float)
        y1 = torch.tensor(self.data[self.target_column].iloc[idx], dtype=torch.float)

        sample_mask = self.data[self.sample_mask_column].iloc[idx]

        full_set = set(range(self._max_n))

        if self.invert_mask:
            sample_mask = list(full_set - set(sample_mask))

        sample_mask = torch.tensor(sample_mask, dtype=torch.int64) + 0

        return fp1, y1, sample_mask
