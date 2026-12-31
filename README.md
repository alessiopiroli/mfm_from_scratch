# MFM from scratch
<div style="display: flex; gap: 5px;">
<a href="https://arxiv.org/pdf/2206.07706">
<img src="https://img.shields.io/badge/Arxiv-Paper-green" alt="Arxiv Paper" />
</a>
</div>


Implementing ["Masked Frequency Modeling For Self-Supervised Visual Pre-Training"](https://arxiv.org/pdf/2206.07706) from scratch.

### Clone and install dependencies
``` 
git clone https://github.com/alessiopiroli/mfm_from_scratch
cd mfm_from_scratch
uv sync --locked
```

### Train
``` 
uv run train.py mfm/config/mfm_config.yaml
```

### Visualize
```
uv run visualize.py mfm/config/mfm_config.yaml
```

### Qualitative results
> Qualitative reconstruction of missing frequency components from high-pass and low-pass filtered images in the PASCAL VOC 2007 test set.

<p align="center">
  <img src="artifacts/mfm.webp" alt="Qualitative reconstruction results of high-pass and low-pass filters on Pascal VOC test images.">
</p>