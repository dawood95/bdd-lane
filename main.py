import torch
import argparse
import pytorch_lightning as pl

from pathlib import Path
from torch.optim import Adam
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from pytorch_lightning.callbacks import ModelCheckpoint

from src.data import CurveLanesDataModule
from src.model import LSTR

parser = argparse.ArgumentParser()

parser.add_argument("--data-root", type=Path, required=True)

parser.add_argument("--num-lanes", type=int, default=7)
parser.add_argument("--backbone-pretrained", type=bool, default=True)

parser.add_argument("--encoder-dim", type=int, default=256)
parser.add_argument("--encoder-num-head", type=int, default=8)
parser.add_argument("--encoder-ffdim", type=int, default=1024)
parser.add_argument("--encoder-dropout", type=int, default=0.1)

parser.add_argument("--decoder-dim", type=int, default=256)
parser.add_argument("--decoder-num-head", type=int, default=8)
parser.add_argument("--decoder-ffdim", type=int, default=1024)
parser.add_argument("--decoder-dropout", type=int, default=0.1)

parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--image-height", type=int, default=360)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--precision", type=int, choices=[16, 32], default=32)

parser.add_argument("--num-workers", type=int, default=0)
parser.add_argument("--cuda", action="store_true")

args = parser.parse_args()


class LaneDetector(pl.LightningModule):

    def __init__(self, model, lr):

        super().__init__()

        self.model = model
        self.lr    = lr

    def lstr_loss(self, pred, label):

        x, y, mask = label[:, :, :, 0], label[:, :, :, 1], label[:, :, :, 2]

        y_clone = y.clone()
        y[mask == 0] = float("inf")
        start_y = y.min(-1)[0]
        y[mask == 0] = 0
        end_y = y.max(-1)[0]

        batch_size, num_lanes, num_pts, _ = label.shape

        k = pred[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        m = pred[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        n = pred[:, :, 2].unsqueeze(-1).unsqueeze(-1)
        b = pred[:, :, 3].unsqueeze(-1).unsqueeze(-1)
        f = pred[:, :, 4].unsqueeze(-1).unsqueeze(-1)
        s = pred[:, :, 5]
        e = pred[:, :, 6]
        c = pred[:, :, 7] # [num_pred_lanes, batch_size]

        # Calculate confidence loss assuming no lanes
        conf_tgt  = torch.zeros_like(c.T)
        conf_loss = F.binary_cross_entropy_with_logits(c.T, conf_tgt, reduction='none')

        # Compute cost matrix
        k = k.expand(-1, -1, num_lanes, num_pts)
        m = m.expand(-1, -1, num_lanes, num_pts)
        n = n.expand(-1, -1, num_lanes, num_pts)
        b = b.expand(-1, -1, num_lanes, num_pts)
        f = f.expand(-1, -1, num_lanes, num_pts)

        cost  = (k / ((y - f) ** 2))
        cost += (m / (y - f))
        cost += n - x + (b * y)
        cost -= (b * f)
        cost *= mask

        num_valid_pts = mask.sum(-1)
        cost = cost.abs().sum(-1) / (num_valid_pts + 1e-7)
        cost_matrix = cost.cpu().detach()

        # Cost -> [num_pred_lanes, batch_size, num_gt_lanes]
        hungarian_loss = 0
        start_end_loss = 0
        for b in range(batch_size):
            _hungarian_loss = 0
            _start_end_loss = 0

            # Hungarian Matching
            _cost_matrix = cost_matrix[:, b, num_valid_pts[b] != 0]
            row, col = linear_sum_assignment(_cost_matrix)

            # Accumulate matched loss
            for i, j in zip(row, col):
                _hungarian_loss += cost[i, b, j]
                _start_end_loss += F.mse_loss(s[i, b], start_y[b, j])
                _start_end_loss += F.mse_loss(e[i, b], end_y[b, j])
                conf_loss[b, i] = F.binary_cross_entropy_with_logits(c[i, b].unsqueeze(-1),
                                                         torch.Tensor([1]).type_as(c))

            # Normalize loss
            _hungarian_loss /= len(row)
            _start_end_loss /= len(row)

            hungarian_loss += _hungarian_loss
            start_end_loss += _start_end_loss

        # Normalize for batch size
        hungarian_loss /= batch_size
        start_end_loss /= batch_size
        conf_loss = conf_loss.mean()

        return hungarian_loss, start_end_loss, 0.1*conf_loss

    def training_step(self, batch, batch_idx):

        img, label = batch
        pred = self.model(img)
        loss = self.lstr_loss(pred, label)
        match_loss, boundary_loss, conf_loss = loss
        loss = match_loss + boundary_loss + conf_loss

        self.log('train_match_loss', match_loss, on_step=True, on_epoch=True)
        self.log('train_boundary_loss', boundary_loss, on_step=True, on_epoch=True)
        self.log('train_conf_loss', conf_loss, on_step=True, on_epoch=True)

        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):

        img, label = batch
        pred = self.model(img)
        loss = self.lstr_loss(pred, label)
        match_loss, boundary_loss, conf_loss = loss
        loss = match_loss + boundary_loss + conf_loss

        self.log('val_match_loss', match_loss, on_step=True, on_epoch=True)
        self.log('val_boundary_loss', boundary_loss, on_step=True, on_epoch=True)
        self.log('val_conf_loss', conf_loss, on_step=True, on_epoch=True)

        self.log('val_loss', loss, prog_bar=True, on_step=True, on_epoch=True)

        return loss

    def test_step(self, batch, batch_idx):

        img, label = batch
        pred = self.model(img)
        loss = self.lstr_loss(pred, label)
        match_loss, boundary_loss, conf_loss = loss
        loss = match_loss + boundary_loss + conf_loss

        self.log('test_match_loss', match_loss, on_step=True, on_epoch=True)
        self.log('test_boundary_loss', boundary_loss, on_step=True, on_epoch=True)
        self.log('test_conf_loss', conf_loss, on_step=True, on_epoch=True)

        self.log('test_loss', loss, prog_bar=True, on_step=True, on_epoch=True)

        return

    def configure_optimizers(self):
        return Adam(self.model.parameters(), lr=self.lr)

if __name__ == "__main__":

    if args.cuda:
        accelerator = 'ddp'
        num_gpus = -1
    else:
        accelerator = None
        num_gpus = 0

    data_module = CurveLanesDataModule(args.data_root, args.batch_size,
                                       args.image_height, args.num_workers)

    lstr_model = LSTR(args.num_lanes, args.backbone_pretrained,
                      args.encoder_dim, args.encoder_num_head,
                      args.encoder_ffdim, args.encoder_dropout,
                      args.decoder_dim, args.decoder_num_head,
                      args.decoder_ffdim, args.decoder_dropout)

    lt_module = LaneDetector(lstr_model, args.lr)
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        dirpath='training_logs',
        filename='lane-detector-{epoch:02d}',
        save_top_k=3,
        save_last=True,
        mode='min',
    )
    
    trainer = pl.Trainer(
        accelerator=accelerator, gpus=num_gpus,
        terminate_on_nan=True, benchmark=True,
        precision=args.precision,
        gradient_clip_val=0.5, callbacks=[checkpoint_callback],
    )

    trainer.fit(lt_module, datamodule=data_module)
