# Copyright (c) 2021-2022, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import os

import numpy as np
from pytorch_lightning import LightningDataModule
from sklearn.model_selection import KFold
from utils.utils import get_config_file, get_task_code, print0

from data_loading.dali_loader import fetch_dali_loader

# 5-fold CV: val_idx per fold (0-based). train_idx = all - val_idx.
N_SAMPLES = 261
FOLD_VAL_IDXS = [
    [7, 9, 27, 32, 33, 48, 51, 54, 59, 61, 62, 63, 70, 72, 82, 86, 89, 90, 92, 94, 96, 101, 111, 114, 118, 123, 138, 140, 146, 152, 156, 158, 161, 165, 167, 169, 172, 190, 193, 200, 205, 206, 216, 229, 231, 234, 236, 242, 251, 252, 254, 257, 258],
    [0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 52, 53, 55, 56, 57, 58, 60],
    [64, 65, 66, 67, 68, 69, 71, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83, 84, 85, 87, 88, 91, 93, 95, 97, 98, 99, 100, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 115, 116, 117, 119, 120, 121, 122, 124, 125, 126, 127, 128, 129],
    [130, 131, 132, 133, 134, 135, 136, 137, 139, 141, 142, 143, 144, 145, 147, 148, 149, 150, 151, 153, 154, 155, 157, 159, 160, 162, 163, 164, 166, 168, 170, 171, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 191, 192, 194],
    [195, 196, 197, 198, 199, 201, 202, 203, 204, 207, 208, 209, 210, 211, 212, 213, 214, 215, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 230, 232, 233, 235, 237, 238, 239, 240, 241, 243, 244, 245, 246, 247, 248, 249, 250, 253, 255, 256, 259, 260],
]


def get_fold_splits(fold):
    """Return (train_idx, val_idx) for given fold (0-based)."""
    val_idx = FOLD_VAL_IDXS[fold]
    train_idx = sorted(set(range(N_SAMPLES)) - set(val_idx))
    return train_idx, val_idx


class DataModule(LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.data_path = get_data_path(args)
        self.kfold = get_kfold_splitter(args.nfolds)
        self.kwargs = {
            "dim": self.args.dim,
            "seed": self.args.seed,
            "gpus": self.args.gpus,
            "nvol": self.args.nvol,
            "layout": self.args.layout,
            "overlap": self.args.overlap,
            "benchmark": self.args.benchmark,
            "num_workers": self.args.num_workers,
            "oversampling": self.args.oversampling,
            "test_batches": self.args.test_batches,
            "train_batches": self.args.train_batches,
            "invert_resampled_y": self.args.invert_resampled_y,
            "patch_size": get_config_file(self.args)["patch_size"],
        }
        self.train_imgs, self.train_lbls, self.val_imgs, self.val_lbls, self.test_imgs = ([],) * 5

    def setup(self, stage=None):
        meta = load_data(self.data_path, "*_meta.npy")
        orig_lbl = load_data(self.data_path, "*_orig_lbl.npy")
        imgs, lbls = load_data(self.data_path, "*_x.npy"), load_data(self.data_path, "*_y.npy")
        self.test_imgs, test_meta = get_test_fnames(self.args, self.data_path, meta)

        if self.args.exec_mode != "predict" or self.args.benchmark:
            train_idx, val_idx = get_fold_splits(self.args.fold)
            orig_lbl, meta = get_split(orig_lbl, val_idx), get_split(meta, val_idx)
            self.kwargs.update({"orig_lbl": orig_lbl, "meta": meta})
            self.train_imgs, self.train_lbls = get_split(imgs, train_idx), get_split(lbls, train_idx)
            self.val_imgs, self.val_lbls = get_split(imgs, val_idx), get_split(lbls, val_idx)

            if self.args.gpus > 1:
                rank = int(os.getenv("LOCAL_RANK", "0"))
                self.val_imgs = self.val_imgs[rank :: self.args.gpus]
                self.val_lbls = self.val_lbls[rank :: self.args.gpus]
        else:
            self.kwargs.update({"meta": test_meta})
        print0(f"{len(self.train_imgs)} training, {len(self.val_imgs)} validation, {len(self.test_imgs)} test examples")
   

    def train_dataloader(self):
        return fetch_dali_loader(self.train_imgs, self.train_lbls, self.args.batch_size, "train", **self.kwargs)

    def val_dataloader(self):
        return fetch_dali_loader(self.val_imgs, self.val_lbls, 1, "eval", **self.kwargs)

    def test_dataloader(self):
        if self.kwargs["benchmark"]:
            return fetch_dali_loader(self.train_imgs, self.train_lbls, self.args.val_batch_size, "test", **self.kwargs)
        return fetch_dali_loader(self.test_imgs, None, 1, "test", **self.kwargs)


def get_split(data, idx):
    return list(np.array(data)[idx])


def load_data(path, files_pattern, non_empty=True):
    data = sorted(glob.glob(os.path.join(path, files_pattern)))
    #if non_empty:
        #assert len(data) > 0, f"No data found in {path} with pattern {files_pattern}"
    return data


def get_kfold_splitter(nfolds):
    return KFold(n_splits=nfolds, shuffle=True, random_state=12345)

"""
def get_test_fnames(args, data_path, meta=None):
    kfold = get_kfold_splitter(args.nfolds)
    test_imgs = load_data(data_path, "*_x.npy", non_empty=False)
    if args.exec_mode == "predict" and "val" in data_path:
        _, val_idx = list(kfold.split(test_imgs))[args.fold]
        test_imgs = sorted(get_split(test_imgs, val_idx))
        if meta is not None:
            meta = sorted(get_split(meta, val_idx))
    return test_imgs, meta
"""
def get_test_fnames(args, data_path, meta=None):
    test_imgs = load_data(data_path, "*_x.npy", non_empty=False)
    if args.exec_mode == "predict":
        _, val_idx = get_fold_splits(args.fold)
        test_imgs = get_split(test_imgs, val_idx)
        if meta is not None:
            meta = get_split(meta, val_idx)
    return test_imgs, meta

"""
def get_test_fnames(args, data_path, meta=None):
    test_imgs = load_data(data_path, "*_x.npy", non_empty=False)
    return test_imgs, meta
"""

def get_data_path(args):
    if args.data != "/data":
        return args.data
    data_path = os.path.join(args.data, get_task_code(args))
    if args.exec_mode == "predict" and not args.benchmark:
        data_path = os.path.join(data_path, "test")
    return data_path