import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.dataset.VOC_dataset import VOCDataset
from mfm.model.vit_model import ViT
from mfm.utils.misc import get_device, save_visualization, setup_logging


class Visualizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dict_path = self.cfg.LOGGING.trained_model
        self.media_dir = self.cfg.LOGGING.media_dir
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.dataset = VOCDataset(self.cfg, split="val")
        self.dataloader = DataLoader(self.dataset, batch_size=1, shuffle=False)

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = ViT(self.cfg).to(self.device)
        state_dict = torch.load(self.state_dict_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def visualize(self, n_samples=10):
        pbar = tqdm(self.dataloader, total=n_samples, desc="Creating visualizations")

        with torch.no_grad():
            for idx, (orig, filt, mask) in enumerate(pbar):
                if idx >= n_samples:
                    break

                orig, filt, mask = (
                    orig.to(self.device),
                    filt.to(self.device),
                    mask.to(self.device),
                )
                pred = self.model(filt)
                save_visualization(orig, filt, pred, mask, self.media_dir, idx)
