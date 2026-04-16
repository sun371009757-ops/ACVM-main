

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class createCIFAR(Dataset):
    def __init__(self, mat, labels, sample_indices, transforms):
        self.mat = mat
        self.labels = labels
        self.index = sample_indices
        self.transforms = transforms

    def __getitem__(self, item):
        image = self.mat[item % len(self.labels)]
        label = self.labels[item % len(self.labels)]
        image = np.transpose(image, (1, 2, 0))
        image = Image.fromarray(np.uint8(image))
        image = self.transforms(image).float()
        if self.index is None:
            return image, label
        else:
            index = self.index[item % len(self.labels)]
            return image, label, index

    def __len__(self):
        return len(self.labels)
