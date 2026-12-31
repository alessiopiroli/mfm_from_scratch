import logging
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary


def get_filenames(path):
    with open(path, "r") as f:
        image_names = f.read().split()

    return image_names


def get_filepaths(filenames, folder_path, root):
    filepaths = []
    ext = ".jpg"

    for filename in filenames:
        filepath = Path.joinpath(root, folder_path, filename).with_suffix(ext)

        if not filepath.exists():
            raise ValueError(f"Image path {filepath} does not exist")

        filepaths.append(filepath)

    return filepaths


def setup_logging(config):
    base_dir = config.LOGGING.logging_dir
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    experiment_dir = os.path.join(base_dir, f"exp_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    log_file = os.path.join(experiment_dir, "log.log")
    logger = logging.getLogger("logger")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(log_file, mode="a")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    tb_dir = os.path.join(experiment_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    logger.info(f"Experiment logs saved to: {experiment_dir}")

    return logger, writer, experiment_dir


def get_device(logger):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Device: {device}")

    return device


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return edict(config)


def log_model(cfg, logger, model, device):
    B = cfg.TRAINING.batch_size
    img_size = cfg.ViT.img_size
    img = torch.randn(B, 3, img_size, img_size, device=device)

    model_summary = summary(model, input_data=[img], verbose=0)

    logger.info(f"Model summary:\n{model_summary}")


def compute_fft(x):
    spectrum = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
    shifted = torch.fft.fftshift(spectrum, dim=(-2, -1))

    return shifted


def get_lowpass(spectrum, center_distances, radius):
    mask = center_distances <= radius
    lowpass = spectrum * mask

    return lowpass, mask


def get_highpass(spectrum, center_distances, radius):
    mask = center_distances >= radius
    highpass = spectrum * mask

    return highpass, mask


def inverse_fft(spectrum):
    image = torch.fft.ifftshift(spectrum, dim=(-2, -1))
    image = torch.fft.ifft2(image, dim=(-2, -1), norm="ortho")
    image = image.real

    return image


def log_epoch(
    logger, writer, epoch, n_epochs, train_loss, val_loss, experiment_dir, model
):
    logger.info(
        f"Epoch {epoch+1}/{n_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
    )

    writer.add_scalars("loss", {"train": train_loss, "validation": val_loss}, epoch + 1)

    save_path = os.path.join(experiment_dir, f"model_epoch_{epoch+1}.pth")
    torch.save(model.state_dict(), save_path)


def save_mfm_visualization(orig, filt, pred, mask, save_path, loss_val=None):
    if orig.ndim == 4:
        orig = orig.squeeze(0)
    if filt.ndim == 4:
        filt = filt.squeeze(0)
    if pred.ndim == 4:
        pred = pred.squeeze(0)
    if mask.ndim == 3:
        mask = mask.squeeze(0)

    orig = orig.detach().cpu()
    filt = filt.detach().cpu()
    pred = pred.detach().cpu()
    keep_mask = mask.detach().cpu().bool()
    miss_mask = ~keep_mask

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def _unnormalize(t):
        return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    def _log_mag(spec):
        return torch.log1p(torch.abs(spec).mean(dim=0)).numpy()

    is_lowpass = bool(
        keep_mask[keep_mask.shape[0] // 2, keep_mask.shape[1] // 2].item()
    )
    filter_type = "Low-pass" if is_lowpass else "High-pass"

    orig_spec = compute_fft(orig)
    filt_spec = orig_spec * keep_mask
    target_spec = orig_spec * miss_mask
    pred_spec = compute_fft(pred)
    pred_masked_spec = pred_spec * miss_mask
    combined_spec = filt_spec + pred_masked_spec

    target_img = inverse_fft(target_spec)
    pred_masked_img = inverse_fft(pred_masked_spec)
    combined_img = inverse_fft(combined_spec)

    images = [
        ("Original", _unnormalize(orig)),
        (f"Input ({filter_type})", _unnormalize(filt)),
        ("Target (Missing Freqs)", _unnormalize(target_img)),
        ("Pred (Missing Freqs)", _unnormalize(pred_masked_img)),
        ("Combined (Input + Pred)", _unnormalize(combined_img)),
    ]
    spectra = [
        ("Original Spectrum", _log_mag(orig_spec)),
        ("Input Spectrum", _log_mag(filt_spec)),
        ("Target Spectrum", _log_mag(target_spec)),
        ("Pred Masked Spectrum", _log_mag(pred_masked_spec)),
        ("Combined Spectrum", _log_mag(combined_spec)),
    ]

    vmax = float(max(s.max() for _, s in spectra))

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    if loss_val is not None:
        fig.suptitle(f"{filter_type} Input — MFM Loss: {loss_val:.4f}", fontsize=14)

    for col, (title, img) in enumerate(images):
        axes[0, col].imshow(img)
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].axis("off")

    for col, (title, spec) in enumerate(spectra):
        axes[1, col].imshow(spec, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[1, col].set_title(title, fontsize=11)
        axes[1, col].axis("off")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def unnormalize_image(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()

    return img


def get_log_spectrum(spectrum):
    magnitude = torch.abs(spectrum).mean(dim=0)
    log_spectrum = torch.log1p(magnitude).numpy()

    return log_spectrum


def save_visualization(orig, filt, pred, mask, save_dir, idx):
    os.makedirs(save_dir, exist_ok=True)

    orig = orig.squeeze(0).detach().cpu()
    filt = filt.squeeze(0).detach().cpu()
    pred = pred.squeeze(0).detach().cpu()
    keep_mask = mask.squeeze(0).detach().cpu().bool()
    miss_mask = ~keep_mask

    center = keep_mask.shape[0] // 2
    filter_type = "Low-pass" if keep_mask[center, center].item() else "High-pass"

    orig_spec = compute_fft(orig)
    filt_spec = orig_spec * keep_mask
    target_spec = orig_spec * miss_mask
    pred_spec = compute_fft(pred)
    pred_masked_spec = pred_spec * miss_mask
    combined_spec = filt_spec + pred_masked_spec

    target_img = inverse_fft(target_spec)
    pred_masked_img = inverse_fft(pred_masked_spec)
    combined_img = inverse_fft(combined_spec)

    images = [
        ("Original", unnormalize_image(orig)),
        (f"Input ({filter_type})", unnormalize_image(filt)),
        ("Target (Missing Freqs)", unnormalize_image(target_img)),
        ("Pred (Missing Freqs)", unnormalize_image(pred_masked_img)),
        ("Combined (Input + Pred)", unnormalize_image(combined_img)),
    ]
    spectra = [
        ("Original Spectrum", get_log_spectrum(orig_spec)),
        ("Input Spectrum", get_log_spectrum(filt_spec)),
        ("Target Spectrum", get_log_spectrum(target_spec)),
        ("Pred Masked Spectrum", get_log_spectrum(pred_masked_spec)),
        ("Combined Spectrum", get_log_spectrum(combined_spec)),
    ]

    vmax = float(max(spec.max() for _, spec in spectra))

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    for col, (title, img) in enumerate(images):
        axes[0, col].imshow(img)
        axes[0, col].set_title(title)
        axes[0, col].axis("off")

    for col, (title, spec) in enumerate(spectra):
        axes[1, col].imshow(spec, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[1, col].set_title(title)
        axes[1, col].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"sample_{idx}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
