import torch

from torch import optim
from torch.optim import lr_scheduler

from models.linknet import Linknet as Model
from data import load_bddlane, train_labels
from trainer import Trainer
from utils import Logger

PROJECT_NAME = 'bdd-lane'

def main(args, commit_id):

    # Logging
    logger = Logger(args.log_root, PROJECT_NAME, commit_id,
                    comment=args.comment, disabled=(not args.track))

    # Data
    data = load_cityscapes(args.data_root, args.image_size,
                           args.batch_size, args.num_workers, args.cuda)

    # Model
    model = Model(num_classes=(len(train_labels.keys())))
    if args.pretrained:
        model.load_state_dict(torch.load(args.pretrained).cpu())
    if args.cuda:
        model = model.cuda()
        model = torch.nn.DataParallel(model)

    # Optimizer
    optimizer = optim.Adam(
        params       = model.parameters(),
        lr           = args.lr,
        amsgrad      = args.amsgrad,
        weight_decay = args.weight_decay
    )

    # LR Scheduler
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
                                               mode='min',
                                               factor=0.25,
                                               threshold=1e-3,
                                               patience=args.lr_patience,
                                               min_lr=1e-5,
                                               verbose=True)

    # Trainer
    trainer = Trainer(data, model, optimizer, scheduler, logger, args.cuda)

    # Seed
    torch.manual_seed(0)
    if args.cuda:
        torch.cuda.manual_seed(0)

    # Start
    trainer.run(args.epoch)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-root'    , type=str, default='~/Experiments/')
    parser.add_argument('--data-root'   , type=str, required=True)
    parser.add_argument('--image-size'  , type=int, default=512)
    parser.add_argument('--pretrained'  , type=str, default='')
    parser.add_argument('--batch-size'  , type=int, default=16)
    parser.add_argument('--epoch'       , type=int, default=500)
    parser.add_argument('--num-workers' , type=int, default=1)
    parser.add_argument('--lr'          , type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--amsgrad'     , action='store_true', default=False)
    parser.add_argument('--lr-patience' , type=int, default=5)
    parser.add_argument('--cuda'        , action='store_true', default=False)
    parser.add_argument('--track'       , action='store_true', default=False)
    parser.add_argument('--comment'     , type=str, default='')
    args = parser.parse_args()

    import git, os
    dirname = os.path.dirname(os.path.realpath(__file__))
    repo = git.repo.Repo(dirname)

    if args.track and repo.is_dirty():
        print("Good git habits save lives. Please commit.")
        exit(-1)

    main(args, repo.commit().hexsha)
