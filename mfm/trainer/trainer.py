import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.dataset.VOC_dataset import VOCDataset
from mfm.loss.mfm_loss import MFMLoss
from mfm.model.vit_model import ViT
from mfm.utils.misc import get_device, log_epoch, log_model, setup_logging


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_epochs = self.cfg.TRAINING.n_epochs
        self.batch_size = self.cfg.TRAINING.batch_size
        self.init_lr = float(self.cfg.TRAINING.init_lr)
        self.max_lr = float(self.cfg.TRAINING.max_lr)
        self.min_lr = float(self.cfg.TRAINING.min_lr)
        self.warmup_ep = self.cfg.TRAINING.warmup_ep
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)

        self.build_model()
        self.build_dataloaders()

        self.total_steps = len(self.train_loader) * self.n_epochs
        self.warmup_steps = len(self.train_loader) * self.warmup_ep
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.max_lr)
        self.lr_scheduler1 = torch.optim.lr_scheduler.LinearLR(
            optimizer=self.optimizer,
            start_factor=(self.init_lr / self.max_lr),
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )
        self.lr_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=self.optimizer,
            T_max=(self.total_steps - self.warmup_steps),
            eta_min=self.min_lr,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer=self.optimizer,
            schedulers=[self.lr_scheduler1, self.lr_scheduler2],
            milestones=[self.warmup_steps],
        )

        self.loss_fn = MFMLoss(self.cfg)
        self.training_steps = 1
        self.validation_steps = 1

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = ViT(self.cfg).to(self.device)
        log_model(self.cfg, self.logger, self.model, self.device)

    def build_dataloaders(self):
        if self.cfg.DATA.dataset == "VOC0712":
            self.train_dataset = VOCDataset(self.cfg, split="train")
            self.val_dataset = VOCDataset(self.cfg, split="val")
        else:
            raise ValueError(f"Can't recognize dataset {self.cfg.DATA.dataset}")

        self.train_loader = DataLoader(
            self.train_dataset,
            self.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            self.batch_size,
            shuffle=False,
            num_workers=4,
            persistent_workers=True,
        )

    def train(self):
        for epoch in range(self.n_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate_one_epoch(epoch)

            log_epoch(
                self.logger,
                self.writer,
                epoch,
                self.n_epochs,
                train_loss,
                val_loss,
                self.experiment_dir,
                self.model,
            )

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Training epoch {epoch+1}")

        for orig, filt, mask in pbar:
            self.optimizer.zero_grad()

            orig, filt, mask = (
                orig.to(self.device),
                filt.to(self.device),
                mask.to(self.device),
            )
            pred = self.model(filt)
            loss = self.loss_fn(orig, pred, mask)

            loss.backward()
            self.optimizer.step()
            self.lr_scheduler.step()
            self.writer.add_scalar(
                "LR", self.lr_scheduler.get_last_lr()[0], self.training_steps
            )
            total_loss += loss.item()

            self.writer.add_scalar(
                "Training-Step-Loss", loss.item(), self.training_steps
            )
            self.training_steps += 1

        return total_loss / len(self.train_loader)

    def validate_one_epoch(self, epoch):
        self.model.eval()
        total_loss = 0.0
        pbar = tqdm(self.val_loader, desc=f"Validating epoch {epoch+1}")

        with torch.no_grad():
            for orig, filt, mask in pbar:
                orig, filt, mask = (
                    orig.to(self.device),
                    filt.to(self.device),
                    mask.to(self.device),
                )
                pred = self.model(filt)

                loss = self.loss_fn(orig, pred, mask)
                total_loss += loss.item()

                self.writer.add_scalar(
                    "Validating-Step-Loss", loss.item(), self.validation_steps
                )
                self.validation_steps += 1

        return total_loss / len(self.val_loader)
