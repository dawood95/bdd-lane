import numpy as np
from tqdm import tqdm

class Trainer:

    def __init__(self, data, model, optimizer, scheduler, logger, cuda):

        self.train_loader = data[0]
        self.val_loader   = data[1]
        self.labels       = data[2]
        self.model        = model
        self.optim        = optimizer
        self.sched        = scheduler
        self.logger       = logger
        self.cuda         = cuda

        self.epoch      = 0
        self.train_step = 0
        self.val_step   = 0

        self.best_loss = np.inf

    def run(self, num_epoch):
        for i in range(num_epoch):
            print("\nEpoch #%d\n"%(i+1))

            with self.logger.comet.train():
                train_loss = self.step(self.train_loader, train=True)

            with self.logger.comet.validate():
                val_loss   = self.step(self.val_loader, train=False)

            self.sched.step(val_loss)

            self.logger.comet.log_multiple_metrics(
                {
                    'train': train_loss,
                    'val': val_loss
                },
                prefix = 'total_loss',
                step = self.epoch
            )

            self.save(val_loss)
            self.epoch += 1

    def save(self, loss):
        if loss < self.best_loss:
            self.best_loss = loss
            self.logger.save('model_loss.weights', self.model.module.state_dict())
        self.logger.save('model_%d.weights'%self.epoch, self.model.module.state_dict())

    def step(self, data_loader, train):
        if train:
            self.model.train()
            num_iter = 30000 // data_loader.batch_size
        else:
            self.model.eval()
            num_iter = len(data_loader)

        if self.cuda:
            calc_loss = self.model.module.calc_loss
            num_classes = self.model.module.num_classes
            kernel = self.model.module.kernel.cuda()
        else:
            calc_loss = self.model.calc_loss
            num_classes = self.model.num_classes
            kernel = self.model.kernel

        total_loss = 0

        data_gen = data_loader.__iter__()
        for _ in tqdm(range(num_iter)):

            img, label, _ = next(data_gen)
            if self.cuda:
                img   = img.cuda(non_blocking=True)
                label = label.cuda(non_blocking=True)

            preds = self.model(img)
            loss  = calc_loss(preds, label, kernel)

            if train:
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()

            loss = loss.item()

            step = self.train_step if train else self.val_step
            self.logger.comet.log_metric("loss", loss, step)

            total_loss += float(loss)

            del img, label, preds, loss, _

            if train:
                self.train_step += 1
            else:
                self.val_step += 1

        total_loss /= num_iter

        t = "Train" if train else "Val"
        print("%s : loss = [%.2f]"%(t, total_loss))

        return total_loss
