from torch.utils.data import DataLoader
from .bdd import BDDLane, class_map

def load_bddlane(data_root, image_size, batch_size, num_workers, cuda):

    train_dataset = BDDLane(data_root, image_size, dtype='train')
    val_dataset   = BDDLane(data_root, image_size, dtype='val')

    train_loader = DataLoader(
        dataset     = train_dataset,
        collate_fn  = BDDLane.collate,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = cuda
    )

    val_loader  = DataLoader(
        dataset     = val_dataset,
        collate_fn  = BDDLane.collate,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = cuda
    )

    return train_loader, val_loader, class_map

train_labels = class_map

__all__ = ["load_bddlane", "train_labels"]

