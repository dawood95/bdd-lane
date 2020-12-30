import argparse
import pytorch_lightning as pl

from pathlib import Path

from .data import CurveLanesDataModule

parser = argparse.ArgumentParser()

parser.add_argument("--data-root", type=Path, required=True)

parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--image-height", type=int, default=360)
parser.add_argument("--lr", type=float, default=1e-3)

parser.add_argument("--num-workers", type=int, default=0)
parser.add_arugment("--cuda", action="store_true")

args = parser.parse_args()


class LaneDetector(pl.LightningModule):

    def __init__(self, model):

        super().__init__()

        self.model = model

    def training_step(self, batch, batch_idx):
        pass

if __name__ == "__main__":

    data_module = CurveLanesDataModule(args.data_root, args.batch_size,
                                       args.image_height, args.num_workers)
