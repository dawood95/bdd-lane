import json
import torch
import numpy as np

from skimage import io, img_as_float32
from skimage.transform import resize

import imgaug.augmenters as iaa
from imgaug.augmentables import LineString, LineStringsOnImage

from pathlib import Path
from torch.utils.data import Dataset
from torchvision.transforms import Normalize

class CurveLanes(Dataset):

    '''
    sample_thresh: distance in px between two consecutive lane points
    '''
    def __init__(self, data_dir, sample_thresh=20, image_height=1440, augment=False):

        super().__init__()

        self.data_dir = Path(data_dir)
        self.data = list((self.data_dir / "images").glob("**/*.jpg"))
        self.sample_thresh = sample_thresh

        augmentations = [
            iaa.Fliplr(0.5),
            iaa.Sometimes(0.3, iaa.Affine(scale=(0.75, 1.25))),
            iaa.Sometimes(0.3, iaa.Affine(translate_percent={
                "x": (-0.2, 0.2), "y": (-0.2, 0.2)
            })),
            iaa.Sometimes(0.5, iaa.Rotate((-30, 30))),
        ]

        imgaug_seq = [iaa.Resize({
            "height": image_height, "width": "keep-aspect-ratio"
        }),]

        if augment: imgaug_seq += augmentations

        self.imgaug_seq = iaa.Sequential(imgaug_seq)
        self.normalize  = Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

    def __getitem__(self, idx):

        # Parse image and label paths
        image_path = self.data[idx]
        image_name = image_path.name.split('.')[0]
        label_path = self.data_dir / "labels" / (image_name + '.lines.json')

        # Load image
        img = io.imread(image_path)
        img = img_as_float32(img)

        # Make sure the img is 1440x2560
        # TODO: Is this a reasonable thing to do? Is there a better way?
        h, w, _ = img.shape
        rescale_factor = np.array([2560 / w, 1440 / h])
        img = resize(img, (1440, 2560), anti_aliasing=True)

        # Load label
        with open(label_path) as F:
            label = json.load(F)

        # Parse label and get array of lanes pts
        lanes = []
        for line in label['Lines']:
            line = [np.array([float(l['x']), float(l['y'])]) for l in line]
            line = [l * rescale_factor for l in line]
            lane = []

            # Interpolate points between given labels for uniform lane points
            start = line[0]
            for pt in line[1:]:
                # add start point to the lane list
                lane.append(start)

                # find unit vector between the two given points
                v = pt - start
                v_norm = np.linalg.norm(v)
                u = v / v_norm

                # sample points between the two points
                while v_norm > self.sample_thresh:
                    start = start + self.sample_thresh*u
                    lane.append(start)
                    v_norm = np.linalg.norm(pt - start)
                start = pt

            lane.append(start)
            lanes.append(lane)

        # Convert lanes to a imgaug line string object
        lanes = LineStringsOnImage.from_xy_arrays(lanes, img.shape)

        # Augment image and lanes
        img, lanes = self.imgaug_seq(image=img, line_strings=lanes)

        # Convert to torch tensor
        img = img.transpose((2, 0, 1))
        img = torch.from_numpy(img.copy()).float()

        # Normalize with imagenet statistic, since pretrained base network
        img = self.normalize(img)

        # Convert each lane pt array to tensor
        lanes = lanes.to_xy_arrays()
        lanes = [torch.Tensor(l).float() for l in lanes]

        # Normalize lanes between 0 - 1
        _, h, w = img.shape
        lanes = [l/torch.Tensor([w, h]) for l in lanes]

        return img, lanes

    def __len__(self):

        return len(self.data)

    '''
    We need to collate manually since each datapoint returns variable number of
    lanes with variable number of pts
    '''
    @staticmethod
    def collate_fn(batch):

        img_list, lane_list = list(zip(*batch))

        # [img, ] -> tensor(imgs)
        imgs = torch.cat([x.unsqueeze(0) for x in img_list], 0)

        # [lanes,] -> tensor(lanes)
        batch_size = len(imgs)
        num_lanes = max([len(l) for l in lane_list])
        num_lane_pts = max([max(len(l) for l in lane) for lane in lane_list])

        # [B, # lanes, # pts, (x, y, mask)]
        lanes = torch.zeros((batch_size, num_lanes, num_lane_pts, 3))
        for b, batch_lanes in enumerate(lane_list):
            for l, _lane in enumerate(batch_lanes):
                lanes[b, l, :len(_lane), :2] = _lane
                lanes[b, l, :len(_lane), 2]  = 1

        return imgs, lanes
