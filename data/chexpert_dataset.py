# chexpert_dataset.py

import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

CHEXPERT_5_CLASSES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']

class ChexpertDataset(Dataset):
    """
    Custom Dataset for CheXpert multi-label classification (5 classes).
    Applies U-Zero (Uncertainty=-1 treated as Negative=0).
    """
    def __init__(self, root_dir, csv_path, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Load the CSV
        self.df = pd.read_csv(csv_path)
        
        # 1. Filter for required columns: Path and the 5 labels
        self.df = self.df[['Path', 'Frontal/Lateral'] + CHEXPERT_5_CLASSES]
        
        # 2. Filter for Frontal views (standard for most CheXpert tasks)
        self.df = self.df[self.df['Frontal/Lateral'] == 'Frontal'].reset_index(drop=True)
        
        # 3. Apply Uncertainty Handling (U-Zero Strategy)
        # - NaN (Missing) -> 0
        # - -1 (Uncertain) -> 0
        # - 1 (Positive) -> 1
        
        for col in CHEXPERT_5_CLASSES:
            # Fill NaN with 0
            self.df[col] = self.df[col].fillna(0)
            # Treat -1 (Uncertain) as 0 (Negative)
            self.df[col] = self.df[col].replace(-1, 0)
        
        # Select the final image paths and labels
        self.image_paths = self.df['Path'].tolist()
        self.labels = self.df[CHEXPERT_5_CLASSES].values.astype(np.float32)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path_relative = self.image_paths[idx]
        img_path_full = os.path.join(self.root_dir, img_path_relative)
        
        # Load image (assuming PIL/Image is used)
        try:
            image = Image.open(img_path_full).convert('RGB')
        except FileNotFoundError:
            # Handle missing files (Note: Recursive call can be dangerous, but we keep it for now)
            print(f"File not found: {img_path_full}. Skipping.")
            return self.__getitem__((idx + 1) % len(self)) 

        if self.transform:
            image = self.transform(image)
        
        # Labels are returned as a torch tensor (shape [5], dtype float32)
        target_tensor = torch.tensor(self.labels[idx], dtype=torch.float32)

        # 🚨 CRITICAL CHANGE: Split the target tensor into a list of 5 single-element tensors
        # This aligns the output format with the Swin model's 5 parallel binary heads.
        target_list = [target_tensor[i].unsqueeze(0) for i in range(len(target_tensor))]

        return image, target_list # Return the image and the list of 5 target tensors