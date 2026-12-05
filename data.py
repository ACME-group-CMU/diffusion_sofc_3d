import os
import re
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
        volume_file: typing.Optional[str] = None,
        img_size: typing.Optional[int] = None,
    ):
        """
        Initialize the Microstructures dataset.

        Two modes:
          * folder (default): each CSV row's #filename is a .npy subvolume inside data_path.
          * file: if volume_file is given, subvolumes are cropped on the fly from that single
            large .npy volume (memory-mapped). Crop offsets come from x,y,z columns in the CSV
            if present, otherwise they are parsed from #filename (indice_<x>_<y>_<z>.npy).
            Offsets are the crop's lower corner along axes 0,1,2; crop edge = img_size.

        Args:
            data_path (str): Path to the data folder (folder mode).
            conditional_csv (str): Path to the conditional data (with #filename as subvolume file name).
            characteristics (list): List of characteristics.
            apply_symmetry (bool): Whether to apply symmetry.
            volume_file (str, optional): Path to the full .npy volume; enables file mode.
            img_size (int, optional): Crop edge length; required in file mode.
        """
        self.data_path = os.path.expanduser(data_path)
        self.apply_sym = apply_symmetry
        self.volume_file = os.path.expanduser(volume_file) if volume_file else None
        self.img_size = img_size
        self._volume = None  # opened lazily per worker in file mode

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

        if self.volume_file is not None:
            self._init_file_mode(df)

    _OFFSET_RE = re.compile(r"(\d+)_(\d+)_(\d+)\.npy$")

    def _init_file_mode(self, df: pd.DataFrame):
        if self.img_size is None:
            raise ValueError("img_size is required when volume_file is given.")
        if self.sr_filenames is not None:
            raise NotImplementedError("#sr_filename is not supported in file mode.")
        if not self.volume_file.endswith(".npy"):
            raise ValueError("volume_file must be an uncompressed .npy (needed for memory-mapping).")

        if {"x", "y", "z"}.issubset(df.columns):
            offsets = df[["x", "y", "z"]].values
        else:
            offsets = []
            for name in self.filenames:
                m = self._OFFSET_RE.search(name)
                if m is None:
                    raise ValueError(
                        f"Cannot parse crop offsets from filename '{name}'; "
                        "expected '..._<x>_<y>_<z>.npy' or x,y,z columns in the CSV."
                    )
                offsets.append([int(g) for g in m.groups()])
        self.offsets = np.asarray(offsets, dtype=np.int64)

        vol_shape = self._spatial_shape(np.load(self.volume_file, mmap_mode="r"))
        ends = self.offsets + self.img_size
        bad = np.any((self.offsets < 0) | (ends > np.array(vol_shape)), axis=1)
        if bad.any():
            i = int(np.argmax(bad))
            raise ValueError(
                f"{bad.sum()} crops fall outside volume of shape {vol_shape} "
                f"(first: '{self.filenames[i]}' at offset {self.offsets[i].tolist()}, size {self.img_size})."
            )

    @staticmethod
    def _spatial_shape(vol: np.ndarray) -> tuple:
        shape = tuple(s for s in vol.shape if s != 1) if vol.ndim > 3 else vol.shape
        if len(shape) != 3:
            raise ValueError(f"volume_file must be a 3D volume, got shape {vol.shape}.")
        return shape

    def _get_volume(self) -> np.ndarray:
        # Opened lazily so each DataLoader worker gets its own memmap (shared via OS page cache).
        if self._volume is None:
            vol = np.load(self.volume_file, mmap_mode="r")
            self._volume = vol.reshape(self._spatial_shape(vol))
        return self._volume

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_volume"] = None  # never pickle the memmap into workers
        return state

    def _load_crop(self, idx: int) -> torch.Tensor:
        x, y, z = self.offsets[idx]
        s = self.img_size
        crop = np.array(self._get_volume()[x : x + s, y : y + s, z : z + s])
        return torch.from_numpy(crop)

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
        if self.volume_file is not None:
            subimage = self._load_crop(idx)
        else:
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


def verify_volume_offsets(
    volume_file: str, data_path: str, conditional_csv: str, img_size: int, n: int = 5
) -> bool:
    """Check that file-mode crops match the pre-extracted folder subvolumes for a few rows."""
    kw = dict(conditional_csv=conditional_csv, characteristics=[], apply_symmetry=False)
    folder_ds = BuildDataset(data_path=data_path, **kw)
    file_ds = BuildDataset(data_path=data_path, volume_file=volume_file, img_size=img_size, **kw)
    rng = np.random.default_rng(0)
    ok = True
    for idx in rng.choice(len(folder_ds), size=min(n, len(folder_ds)), replace=False):
        a, b = folder_ds[int(idx)][0], file_ds[int(idx)][0]
        match = a.shape == b.shape and torch.equal(a, b)
        ok &= match
        print(f"{folder_ds.filenames[idx]}: {'OK' if match else 'MISMATCH'} {tuple(a.shape)} vs {tuple(b.shape)}")
    print("All match." if ok else "Mismatch: check axis order / offset convention.")
    return ok


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Verify file-mode crops against folder subvolumes.")
    p.add_argument("--volume_file", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--img_size", type=int, required=True)
    p.add_argument("--n", type=int, default=5)
    a = p.parse_args()
    verify_volume_offsets(a.volume_file, a.data_path, a.csv, a.img_size, a.n)
