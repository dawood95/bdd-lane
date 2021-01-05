import pytorch_lightning as pl

from pathlib import Path
from torch.utils.data import DataLoader

from .curvelanes import CurveLanes

class CurveLanesDataModule(pl.LightningDataModule):

    '''
    data_root: Path to CurveLanes base dataset
    '''
    def __init__(self, data_root, batch_size=1, image_height=1440, num_workers=0):

        super().__init__()

        self.train_dir = Path(data_root) / 'train'
        self.val_dir   = Path(data_root) / 'valid'
        self.test_dir  = Path(data_root) / 'test'

        self.image_height = image_height
        self.batch_size   = batch_size
        self.num_workers  = num_workers

    def setup(self, stage=None):

        # NOTE: This is going to initialize the dataset on each accelerator.
        # Do we want that ? Does it matter ?
        if stage == 'fit' or stage is None:
            self.train_dataset = CurveLanes(self.train_dir,
                                            image_height=self.image_height,
                                            augment=True)
            self.val_dataset   = CurveLanes(self.val_dir,
                                            image_height=self.image_height,
                                            augment=False)

        if stage == 'test' or stage is None:
            self.test_dataset  = CurveLanes(self.test_dir,
                                            image_height=self.image_height,
                                            augment=False)

    def train_dataloader(self):

        return DataLoader(self.train_dataset,
                          batch_size = self.batch_size,
                          shuffle = True,
                          num_workers = self.num_workers,
                          collate_fn = CurveLanes.collate_fn)

    def val_dataloader(self):

        return DataLoader(self.val_dataset,
                          batch_size = self.batch_size,
                          num_workers = self.num_workers,
                          collate_fn = CurveLanes.collate_fn)

    def test_dataloader(self):

        return DataLoader(self.test_dataset,
                          batch_size = self.batch_size,
                          num_workers = self.num_workers,
                          collate_fn = CurveLanes.collate_fn)
