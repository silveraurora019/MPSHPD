# 文件名: dataloaders/prostate.py
# (修改 __getitem__ 以应用 transform)

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from glob import glob
import random
import logging
import math

class ProstateStaticDataset(Dataset):
    """
    用于联邦学习的静态前列腺数据集加载器。
    
    假定数据已按以下结构预处理 (由 preprocess_prostate_nifti.py 生成):
    - base_path/
      - site1/
        - image_static/
          - slice_00001.pt
          - slice_00002.pt
        - mask_static/
          - slice_00001.pt
          - slice_00002.pt
      - site2/
        ...
    """
    
    def __init__(self, client_idx, base_path, split='train', transform=None):
        self.transform = transform  # 用于运行时的额外增强 (例如翻转, 或 safe_mri_augment)
        self.split = split
        self.client_names = ['site1', 'site2', 'site3', 'site4', 'site5', 'site6']
        client_name = self.client_names[client_idx]

        image_dir = os.path.join(base_path, client_name, 'image_static')
        
        image_files = sorted(glob(os.path.join(image_dir, "*.pt")))
        
        logging.info(f"Client {client_idx} ({client_name}) found {len(image_files)} static slices in {image_dir}.")

        if not image_files:
             logging.warning(f"Client {client_idx} ({client_name}) - No static files found in {image_dir}.")

        random.Random(42).shuffle(image_files)

        total_slices = len(image_files)
        train_idx = math.floor(total_slices * 0.6)
        val_idx = math.floor(total_slices * 0.8)
        
        if split == 'train':
            self.image_list = image_files[:train_idx]
        elif split == 'val':
            self.image_list = image_files[train_idx:val_idx]
        elif split == 'test':
            self.image_list = image_files[val_idx:]
            
        logging.info(f"Client {client_idx} ({client_name}) using split '{split}'. Slices: {len(self.image_list)}")

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        if not self.image_list or idx >= len(self.image_list):
             raise IndexError(f"Index {idx} out of bounds for static slice_pool of size {len(self.image_list)}")

        img_path = self.image_list[idx]
        
        mask_path = img_path.replace(os.sep + 'image_static' + os.sep, os.sep + 'mask_static' + os.sep)
        
        try:
            image_tensor = torch.load(img_path)  # (3, H, W) Float
            mask_tensor = torch.load(mask_path)  # (1, H, W) Long

            mask_tensor = mask_tensor.float()

            # --- 修改：应用运行时的 transform ---
            # (safe_mri_augment 期望 (C, H, W) img 和 (1, H, W) mask,
            #  这与我们加载的 .pt 张量格式完全匹配)
            if self.transform:
                image_tensor, mask_tensor = self.transform(image_tensor, mask_tensor)
            # --- 修改结束 ---
            
            # 损失函数 (loss.py) 期望掩码是 Float 类型 (用于内部 one-hot)
            # (safe_mri_augment 也会返回 Long/Float mask, 在此统一转为 float)
            return image_tensor, mask_tensor.float()
        
        except Exception as e:
            logging.error(f"Error loading static file {img_path} or {mask_path}: {e}")
            # 返回匹配预处理格式的空张量 (假设 384x384)
            # (注意: safe_mri_augment.py 假定 H,W, 但这里是 C,H,W)
            # (ProstateStaticDataset 加载的 .pt 已经是 C,H,W)
            return torch.zeros((3, 384, 384)), torch.zeros((1, 384, 384)).float()