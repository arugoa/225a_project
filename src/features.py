"""GPU feature extraction with frozen DINOv3 ViT-S/16.

Images are resized to cfg['image_size'] (256 -> 16x16 = 256 patches). The cache keeps:

- `patches`: all 384-dimensional patch tokens, later PCA-reduced for patch-GMM training;
- `cls`: one raw 384-dimensional CLS token per image, used directly by the CLS GMM;
- `grid`: spatial grid size, used for reporting and patch heatmaps.

Features are cached in features/<key>.pt and aligned with the manifest row order.
Extraction uses fp16 on CUDA and fp32 on CPU.
"""

import hashlib

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .config import ROOT
from .data import manifest_hash

FEAT_DIR = ROOT / "features"


class _Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(ROOT / self.paths[i]).convert("RGB"))


def cache_path(cfg, df):
    key = hashlib.sha1(
        f"{manifest_hash(df)}|{cfg['backbone']}|{cfg['image_size']}".encode()
    ).hexdigest()[:12]
    return FEAT_DIR / f"{key}.pt"


@torch.inference_mode()
def extract(cfg, df, device):
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(cfg["backbone"])
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(cfg["backbone"], dtype=dtype).to(device).eval()
    n_reg = getattr(model.config, "num_register_tokens", 0)
    S = cfg["image_size"]
    tf = T.Compose(
        [
            T.Resize((S, S), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(proc.image_mean, proc.image_std),
        ]
    )
    loader = DataLoader(
        _Images(df["path"].tolist(), tf),
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        shuffle=False,
    )
    patches, cls = [], []
    for i, x in enumerate(loader):
        h = model(pixel_values=x.to(device, dtype)).last_hidden_state
        cls.append(h[:, 0].cpu())
        patches.append(h[:, 1 + n_reg :].cpu())  # drop CLS + register tokens
        if i % 10 == 0:
            print(f"extract batch {i + 1}/{len(loader)}", flush=True)
    patches, cls = torch.cat(patches), torch.cat(cls)
    g = S // model.config.patch_size
    assert patches.shape[1] == g * g, f"expected {g * g} patches, got {patches.shape[1]}"
    return {"patches": patches, "cls": cls, "grid": g}


def load_features(cfg, df, device):
    """Load cached patch/CLS tensors and grid size, or extract features if absent."""
    path = cache_path(cfg, df)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    FEAT_DIR.mkdir(exist_ok=True)
    feats = extract(cfg, df, device)
    torch.save(feats, path)
    return feats
