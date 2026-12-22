"""Core of the reproduction: data, models, the attack (faithful port) and metrics.

The attack loop mirrors `uap_sgd` in the upstream repo
(razla/I-See-Dead-People-..., commit e6d6967) line by line:
  noise = 0; Adam(lr=0.01); ReduceLROnPlateau(patience=30, factor=0.1, cooldown=30)
  x_adv = x + noise (clamped to [-1, 1] in attack_untargeted.py, NOT clamped in attack_targeted.py)
  loss  = CS(f(x_adv), f(x_ref))            (untargeted, Eq. 2)
        = 1 - CS(f(x_adv), f(x_target))     (targeted, Eq. 3)
        + c * ||noise||_2                   (c = lambda = 0.1, Eq. 4-5)
  noise.clamp_(-eps, eps) after every step  (eps lives in the processor-normalised space, std = 0.5)
Differences from upstream are only device handling (CPU) and options that are OFF by default.
"""
from __future__ import annotations

import io
import json
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(ROOT, "data/raw/flickr30k-test-00000.parquet")
CAPTIONER = "ydshieh/vit-gpt2-coco-en"          # checkpoint used by the upstream code
CAPTIONER_HF = "nlpconnect/vit-gpt2-image-captioning"  # checkpoint cited in the paper
SURROGATE = "google/vit-base-patch16-224-in21k"   # public backbone (extension E2)
# ISDP_DEVICE=cpu|cuda (default: cuda when available). On CPU, ISDP_THREADS=4 makes the port bitwise
# identical to the upstream code on our machine (see results/upstream_check.json).
DEVICE = os.environ.get("ISDP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE == "cpu":
    torch.set_num_threads(int(os.environ.get("ISDP_THREADS", "4")))
else:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------- data
def load_flickr_rows():
    """All rows of the shard: dict(img_id, filename, captions, jpeg bytes)."""
    table = pq.read_table(PARQUET, columns=["img_id", "filename", "caption", "image"])
    for r in table.to_pylist():
        yield {"img_id": r["img_id"], "filename": r["filename"],
               "captions": r["caption"], "jpeg": r["image"]["bytes"]}


def pil_from_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")


# ----------------------------------------------------------------------------- models
@dataclass
class Captioner:
    name: str
    model: object
    processor: object
    tokenizer: object

    @property
    def encoder(self):
        return self.model.encoder

    def to_tensor(self, img: Image.Image) -> torch.Tensor:
        """PIL -> normalised 1x3x224x224 tensor, exactly as the upstream Dataset does."""
        return self.processor(images=img, return_tensors="pt").pixel_values.float().to(DEVICE)

    @torch.no_grad()
    def caption(self, x: torch.Tensor) -> list[str]:
        # identical decoding to upstream utils.predict: max_length=16, num_beams=4
        out = self.model.generate(x, max_length=16, num_beams=4,
                                  return_dict_in_generate=True).sequences
        return [s.strip() for s in self.tokenizer.batch_decode(out, skip_special_tokens=True)]


def load_captioner(loc: str = CAPTIONER) -> Captioner:
    from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel
    model = VisionEncoderDecoderModel.from_pretrained(loc).eval().to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    return Captioner(loc, model, ViTImageProcessor.from_pretrained(loc), AutoTokenizer.from_pretrained(loc))


def load_surrogate_encoder(loc: str = SURROGATE):
    from transformers import ViTModel
    enc = ViTModel.from_pretrained(loc).eval().to(DEVICE)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


class Clip:
    """CLIP ViT-B/32, same model as the paper (used for filtering and the CLIP score)."""

    def __init__(self):
        import clip
        self.clip = clip
        self.model, self.preprocess = clip.load("ViT-B/32", device=DEVICE, jit=False)
        self.model.eval()

    @torch.no_grad()
    def text(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode_text(self.clip.tokenize(texts, truncate=True).to(DEVICE)).float()

    @torch.no_grad()
    def image(self, imgs: list[Image.Image]) -> torch.Tensor:
        """Correct CLIP pipeline: CLIP's own resize/crop/normalisation."""
        return self.model.encode_image(torch.stack([self.preprocess(i) for i in imgs]).to(DEVICE)).float()

    @torch.no_grad()
    def image_upstream(self, x_vit: torch.Tensor) -> torch.Tensor:
        """Upstream evaluation: ViT-normalised tensor ([-1, 1]) fed to CLIP as is."""
        return self.model.encode_image(F.interpolate(x_vit, size=(224, 224), mode="bilinear",
                                                     antialias=True)).float()

    def text_sim(self, a: list[str], b: list[str]) -> list[float]:
        return F.cosine_similarity(self.text(a), self.text(b)).tolist()

    def score(self, imgs: list[Image.Image], texts: list[str]) -> list[float]:
        return F.cosine_similarity(self.image(imgs), self.text(texts)).tolist()

    def score_upstream(self, x_vit: torch.Tensor, texts: list[str]) -> list[float]:
        return F.cosine_similarity(self.image_upstream(x_vit), self.text(texts)).tolist()


# ----------------------------------------------------------------------------- image utils
MEAN = STD = 0.5  # ViTImageProcessor of both ViT-GPT2 checkpoints


def to_pixels(x: torch.Tensor) -> torch.Tensor:
    """normalised -> [0, 1] (clipped)"""
    return (x * STD + MEAN).clamp(0, 1)


def to_png_image(x: torch.Tensor) -> Image.Image:
    """normalised tensor -> 8-bit RGB image (what an attacker actually has to ship)."""
    arr = (to_pixels(x[0].detach().float().cpu()).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def from_png_image(img: Image.Image) -> torch.Tensor:
    """8-bit RGB 224x224 -> normalised tensor (equivalent to processor rescale+normalise)."""
    arr = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0)
    return ((arr.permute(2, 0, 1) - MEAN) / STD).unsqueeze(0).to(DEVICE)


def psnr_ssim(a: Image.Image, b: Image.Image) -> tuple[float, float]:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    A, B = np.asarray(a), np.asarray(b)
    return (float(peak_signal_noise_ratio(A, B, data_range=255)),
            float(structural_similarity(A, B, channel_axis=2, data_range=255)))


# ----------------------------------------------------------------------------- attack
def features(encoder, x: torch.Tensor, kind: str) -> torch.Tensor:
    out = encoder(x)
    if kind == "pooler":          # upstream: encoder(x)[1]  (pooler_output, NOT read by the decoder)
        return out[1]
    if kind == "tokens":          # what the GPT-2 decoder cross-attends to (extension E1)
        return out[0].flatten(1)
    raise ValueError(kind)


@dataclass
class AttackResult:
    x_adv: torch.Tensor
    losses: list = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)
    seconds: float = 0.0
    lr_final: float = 0.0


def attack(encoder, x: torch.Tensor, x_ref: torch.Tensor, *, targeted: bool, eps: float,
           steps: int, lr: float = 0.01, c: float = 0.1, feature: str = "pooler",
           clamp: bool | None = None, snapshot_at: tuple = ()) -> AttackResult:
    """x_ref = x for untargeted, x_target for targeted. Faithful port of upstream uap_sgd."""
    if clamp is None:
        clamp = not targeted  # upstream behaviour (clamp only in attack_untargeted.py)
    t0 = time.time()
    noise = torch.zeros_like(x, requires_grad=True)
    optimizer = Adam([noise], lr=lr)
    scheduler = ReduceLROnPlateau(optimizer=optimizer, patience=30, factor=0.1, cooldown=30)
    with torch.no_grad():
        ref = features(encoder, x_ref, feature).detach()
    res = AttackResult(x_adv=x)
    for epoch in range(steps):
        optimizer.zero_grad()
        x_adv = torch.clamp(x + noise, -1, 1) if clamp else x + noise
        emb = features(encoder, x_adv, feature)
        l2_dist = torch.norm(noise.view(len(noise), -1), p=2, dim=1)
        cs = F.cosine_similarity(emb, ref).mean()
        loss = ((1 - cs) if targeted else cs) + c * l2_dist
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        noise.data.clamp_(-eps, eps)
        res.losses.append(float(loss.item()))
        res.x_adv = x_adv.detach()  # upstream predicts on the x_adv of the last forward pass
        if epoch + 1 in snapshot_at:
            res.snapshots[epoch + 1] = res.x_adv.clone()
    res.seconds = time.time() - t0
    res.lr_final = optimizer.param_groups[0]["lr"]
    return res


# ----------------------------------------------------------------------------- io
def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
