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
        self.lr = float(self.cfg.TRAINING.lr)
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.loss_fn = MFMLoss(self.cfg)
        self.build_dataloaders()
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
