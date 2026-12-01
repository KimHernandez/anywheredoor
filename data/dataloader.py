import matplotlib
import torch
from tqdm import tqdm
from torch.utils import data as data_
import numpy as np

def get_dataloader(dataset, num_subset, shuffle, pin_memory, num_workers):
    # [Optional] choose subset of dataset
    if num_subset is not None:
        num_samples = min(int(num_subset), len(dataset))
        subset_indices = np.random.permutation(len(dataset))[:num_samples]
        dataset = data_.Subset(dataset, subset_indices)

    dataloader = data_.DataLoader(dataset,
                                    batch_size=1,
                                    shuffle=shuffle,
                                    pin_memory=pin_memory,
                                    num_workers=num_workers
                                    )
    
    return dataset, dataloader