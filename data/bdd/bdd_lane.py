import h5py
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils import data
from torchvision import transforms as T

CLASS_MAP = {
    ("lane/crosswalk") : 0,
    ("lane/road curb") : 1,
    ("lane/single white", "solid") : 2,
    ("lane/single white", "dashed") : 3,
    ("lane/double white", "solid") : 4,
    ("lane/double white", "dashed") : 5,
    ("lane/single yellow", "solid") : 6,
    ("lane/single yellow", "dashed") : 7,
    ("lane/double yellow", "solid") : 8,
    ("lane/double yellow", "dashed") : 9,
}
NUM_CLASSES = len(CLASS_MAP)

class BDDLane(data.Dataset):

    def __init__(self, root_dir, image_size=512, dtype='train'):
        super().__init__()

        label_dir = Path(root_dir) / 'lanes' / dtype
        image_dir = Path(root_dir) / 'images' / '100k' / dtype

        images = sorted(list(image_dir.glob('**/*.jpg')))
        labels = sorted(list(label_dir.glob('**/*.png')))
        insts  = sorted(list(label_dir.glob('**/*.t')))

        norm_mean = [0.485, 0.456, 0.406]
        norm_std  = [0.229, 0.224, 0.225]

        image_transforms = T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(norm_mean, norm_std),
        ])

        self.images = images
        self.labels = labels
        self.image_transforms = image_transforms

    def __getitem__(self, idx):
        from torch.nn import functional as F
        img   = Image.open(self.images[idx]).convert('RGB')
        label = np.array(Image.open(self.labels[idx]))

        h, w = label.shape
        heatmap = torch.zeros((NUM_CLASSES, h, w))
        for i in range(NUM_CLASSES):
            heatmap[i] = torch.Tensor(np.array(label == i+1, dtype=np.float32))

        instances = []
        '''
        for i in range(NUM_CLASSES):
            instances.append([])
            inst_arr = label.get('instances').get(str(i))
            for k in inst_arr.keys():
                x, y = np.array(inst_arr.get(k)).T
                instances[-1].append((x, y))
        '''

        img = self.image_transforms(img)
        heatmap = torch.Tensor(heatmap)

        return img, heatmap, instances

    def __len__(self):
        return len(self.images)

    @staticmethod
    def collate(data):
        imgs, hms, insts = [], [], []
        for img, hm, inst in data:
            imgs.append(img.unsqueeze(0))
            hms.append(hm.unsqueeze(0))
            insts.append(inst)
        imgs = torch.cat(imgs)
        hms  = torch.cat(hms)
        return imgs, hms, insts
