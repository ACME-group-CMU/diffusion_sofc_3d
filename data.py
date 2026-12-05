import os
import typing
import warnings
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")


class BuildDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        conditional_csv: str,
        characteristics: list,
        apply_symmetry: bool = True,
    ):
        """
        Initialize the Microstructures dataset.

        Args:
            data_path (str): Path to the data folder.
            conditional_csv (str): Path to the conditional data (with #filename as subvolume file name).
            characteristics (list): List of characteristics.
            apply_symmetry (bool): Whether to apply symmetry.
        """
        self.data_path = os.path.expanduser(data_path)
        self.apply_sym = apply_symmetry

        df = pd.read_csv(conditional_csv)
        self.filenames = df["#filename"].tolist()
        self.sr_filenames = (
            df["#sr_filename"].tolist() if "#sr_filename" in df.columns else None
        )

        if len(characteristics) != 0:
            self.cond_array = df[characteristics].values.astype(np.float32).copy()
        else:
            self.cond_array = None

        if "weight" in df.columns:
            self.weights = df["weight"].values.astype(np.float32)
        else:
            self.weights = np.ones(len(self.filenames), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.filenames)

    def apply_symmetry_transformations(
        self, subimage: torch.Tensor, sr_image: typing.Optional[torch.Tensor] = None
    ):
        """Apply random 3D cube symmetries consistently to target (and optional SR volume)."""
        k_rot = torch.randint(0, 4, (1,)).item()
        k_rot_01 = 2 * torch.randint(0, 2, (1,)).item()
        k_rot_02 = 2 * torch.randint(0, 2, (1,)).item()
        flip_0 = torch.rand(1).item() > 0.5
        flip_1 = torch.rand(1).item() > 0.5
        flip_2 = torch.rand(1).item() > 0.5

        def _transform(vol: torch.Tensor) -> torch.Tensor:
            if k_rot:
                vol = torch.rot90(vol, k=k_rot, dims=(1, 2))
            if k_rot_01:
                vol = torch.rot90(vol, k=k_rot_01, dims=(0, 1))
            if k_rot_02:
                vol = torch.rot90(vol, k=k_rot_02, dims=(0, 2))
            if flip_0:
                vol = torch.flip(vol, dims=[0])
            if flip_1:
                vol = torch.flip(vol, dims=[1])
            if flip_2:
                vol = torch.flip(vol, dims=[2])
            return vol

        subimage = _transform(subimage)
        if sr_image is not None:
            sr_image = _transform(sr_image)
            return subimage, sr_image
        return subimage

    def _load_and_normalize(self, filename: str) -> torch.Tensor:
        filepath = os.path.join(self.data_path, filename)
        arr = np.load(filepath)
        return torch.from_numpy(np.ascontiguousarray(arr))

    def __getitem__(self, idx: int):
        subimage = self._load_and_normalize(self.filenames[idx])
        sr_image = (
            self._load_and_normalize(self.sr_filenames[idx])
            if self.sr_filenames is not None
            else None
        )

        if self.apply_sym:
            if sr_image is not None:
                subimage, sr_image = self.apply_symmetry_transformations(subimage, sr_image)
            else:
                subimage = self.apply_symmetry_transformations(subimage)

        subimage = subimage.float().mul_(2.0 / 255.0).sub_(1.0).squeeze().unsqueeze(0)
        assert subimage.dim() == 4, "Subimage must be a 4D tensor (C, H, W, D)"

        weight = torch.tensor(self.weights[idx], dtype=torch.float32)

        if sr_image is not None:
            sr_image = sr_image.float().mul_(2.0 / 255.0).sub_(1.0).squeeze().unsqueeze(0)

        if self.cond_array is not None:
            conditions = torch.from_numpy(self.cond_array[idx].copy())
            if sr_image is not None:
                return (subimage, conditions, weight, sr_image)
            return (subimage, conditions, weight)
        else:
            if sr_image is not None:
                return (subimage, weight, sr_image)
            return (subimage, weight)
