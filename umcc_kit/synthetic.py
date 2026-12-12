"""
Self-contained synthetic benchmarks & frozen feature extractors for `umcc_kit`:
  - Vision (224x224 2D spatial scenes + frozen CLIP ViT-L/14 2x2 patch grid)
  - Audio  (16 kHz non-speech acoustic events + frozen Whisper-Small 4-slot temporal encoder)
  - Text   (leak-free synthetic QA items for Forward / Reverse Interference auditing)
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Vision: 2D Spatial Scene Renderer & Frozen CLIP Feature Extractor
# ---------------------------------------------------------------------------

COLORS = {
    "red": (220, 45, 45),
    "blue": (40, 100, 225),
    "green": (40, 175, 70),
    "yellow": (235, 200, 35),
    "purple": (155, 65, 205),
    "orange": (235, 130, 35),
}
COLOR_NAMES = list(COLORS.keys())
SHAPES = ["circle", "square", "triangle", "diamond"]


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, cx: int, cy: int, r: int, rgb: Tuple[int, int, int]):
    outline = (25, 25, 25)
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=outline, width=2)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=outline, width=2)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb, outline=outline)
    elif shape == "diamond":
        draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=rgb, outline=outline)


def render_scene(objects: List[Tuple[str, str, int, int, int]], bg_val: int = 242) -> Image.Image:
    img = Image.new("RGB", (224, 224), (bg_val, bg_val, bg_val))
    draw = ImageDraw.Draw(img)
    for col, shp, cx, cy, r in objects:
        _draw_shape(draw, shp, cx, cy, r, COLORS[col])
    return img


def generate_visual_benchmark(n_train: int = 1200, n_test: int = 40, n_cf: int = 20, seed: int = 42):
    rng = random.Random(seed)

    def make_one(idx: int) -> Dict:
        c1, c2 = rng.sample(COLOR_NAMES, 2)
        s1, s2 = rng.sample(SHAPES, 2)
        img = render_scene([(c1, s1, 60, 112, 34), (c2, s2, 164, 112, 34)], rng.randint(232, 248))
        side = "left" if (idx % 2 == 0) else "right"
        ask_color = ((idx // 2) % 2 == 0)
        q = f"What {'color' if ask_color else 'shape'} is the object on the {side}?"
        a = (c1 if side == "left" else c2) if ask_color else (s1 if side == "left" else s2)
        return {"image": img, "question": q, "answer": a}

    tr = [make_one(i) for i in range(n_train)]
    te = [make_one(n_train + i) for i in range(n_test)]
    cf = []
    for i in range(n_cf):
        c1, c2 = rng.sample(COLOR_NAMES, 2)
        s1, s2 = rng.sample(SHAPES, 2)
        cf.append({
            "image_a": render_scene([(c1, s1, 60, 112, 34), (c2, s2, 164, 112, 34)], 242),
            "image_b": render_scene([(c2, s2, 60, 112, 34), (c1, s1, 164, 112, 34)], 242),
            "question": "What color is the object on the left?",
            "answer_a": c1,
            "answer_b": c2,
        })
    return tr, te, cf


@torch.no_grad()
def extract_clip_k4(clip_model, processor, images: List[Image.Image], batch_size: int = 64) -> torch.Tensor:
    out_list = []
    for s in range(0, len(images), batch_size):
        px = processor(images=images[s : s + batch_size], return_tensors="pt")["pixel_values"].to("cuda", dtype=torch.bfloat16)
        patches = clip_model(pixel_values=px, output_hidden_states=True).hidden_states[-2][:, 1:, :].float()
        B, P, D = patches.shape
        g = int(math.sqrt(P))
        grid = patches.view(B, g, g, D).permute(0, 3, 1, 2)
        p4 = F.adaptive_avg_pool2d(grid, (2, 2)).permute(0, 2, 3, 1).reshape(B, 4, D)
        out_list.append(F.normalize(p4, dim=-1).cpu())
    return torch.cat(out_list, dim=0)


# ---------------------------------------------------------------------------
# Audio: Non-Speech Acoustic Synthesizer & Frozen Whisper-Small Extractor
# ---------------------------------------------------------------------------

SOUNDS = ["alarm", "bell", "drum", "bird"]
SR = 16000


def _synth_event(kind: str, dur: float, rng: random.Random) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    if kind == "alarm":
        f1, f2 = 880.0 * rng.uniform(0.95, 1.05), 1320.0 * rng.uniform(0.95, 1.05)
        alt = (np.sin(2 * np.pi * 6.0 * t) > 0).astype(np.float32)
        sig = np.tanh(2.5 * (alt * np.sin(2 * np.pi * f1 * t) + (1.0 - alt) * np.sin(2 * np.pi * f2 * t))) * 0.6
    elif kind == "bell":
        f0 = 1046.5 * rng.uniform(0.95, 1.05)
        sig = (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)) * np.exp(-3.2 * t) * 0.5
    elif kind == "drum":
        sig = np.zeros(n, dtype=np.float32)
        for k in range(int(dur * 3)):
            st = int(k * SR / 3)
            ln = min(int(0.25 * SR), n - st)
            if ln <= 0:
                break
            tt = np.linspace(0.0, ln / SR, ln, endpoint=False, dtype=np.float32)
            phase = 2 * np.pi * np.cumsum(120.0 * np.exp(-10.0 * tt) + 55.0) / SR
            sig[st : st + ln] += (np.sin(phase) * np.exp(-18.0 * tt) * 0.85).astype(np.float32)
    else:  # bird
        sig = np.zeros(n, dtype=np.float32)
        for k in range(int(dur * 2.5)):
            st = int(k * SR / 2.5)
            ln = min(int(0.28 * SR), n - st)
            if ln <= 0:
                break
            tt = np.linspace(0.0, ln / SR, ln, endpoint=False, dtype=np.float32)
            freq = rng.uniform(1700.0, 2000.0) + rng.uniform(1500.0, 1900.0) * (tt / (ln / SR))
            sig[st : st + ln] += (np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.sin(np.pi * tt / (ln / SR)) * 0.6).astype(np.float32)
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 0.015, size=n).astype(np.float32)
    return np.clip(sig + noise, -1.0, 1.0)


def make_audio_clip(events: List[Tuple[str, float, float]], total_dur: float = 4.0, rng: random.Random = None) -> np.ndarray:
    clip = np.zeros(int(SR * total_dur), dtype=np.float32)
    for kind, st_s, d_s in events:
        st = int(st_s * SR)
        ev = _synth_event(kind, d_s, rng)
        end = min(len(clip), st + len(ev))
        clip[st:end] += ev[: end - st]
    return np.clip(clip, -1.0, 1.0)


def generate_audio_benchmark(n_train: int = 1200, n_test: int = 40, n_cf: int = 20, seed: int = 77):
    rng = random.Random(seed)

    def make_one(idx: int) -> Dict:
        s1, s2 = rng.sample(SOUNDS, 2)
        clip = make_audio_clip([(s1, 0.1, 1.6), (s2, 2.2, 1.6)], 4.0, rng)
        if idx % 2 == 0:
            q, a = "What sound occurred first in the audio? (alarm, bell, drum, or bird)", s1
        else:
            q, a = "What sound occurred second in the audio? (alarm, bell, drum, or bird)", s2
        return {"audio": clip, "question": q, "answer": a}

    tr = [make_one(i) for i in range(n_train)]
    te = [make_one(n_train + i) for i in range(n_test)]
    cf = []
    for _ in range(n_cf):
        s1, s2 = rng.sample(SOUNDS, 2)
        cf.append({
            "audio_a": make_audio_clip([(s1, 0.1, 1.6), (s2, 2.2, 1.6)], 4.0, rng),
            "audio_b": make_audio_clip([(s2, 0.1, 1.6), (s1, 2.2, 1.6)], 4.0, rng),
            "question": "What sound occurred first in the audio? (alarm, bell, drum, or bird)",
            "answer_a": s1,
            "answer_b": s2,
        })
    return tr, te, cf


@torch.no_grad()
def extract_whisper_k4(whisper_enc, feat_ext, clips: List[np.ndarray], batch_size: int = 64) -> torch.Tensor:
    out_list = []
    for s in range(0, len(clips), batch_size):
        feats = feat_ext(clips[s : s + batch_size], sampling_rate=SR, return_tensors="pt")["input_features"].to("cuda", dtype=torch.bfloat16)
        hs = whisper_enc(input_features=feats).last_hidden_state[:, :200, :].float()
        pooled = F.adaptive_avg_pool1d(hs.transpose(1, 2), 4).transpose(1, 2)
        out_list.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(out_list, dim=0)


# ---------------------------------------------------------------------------
# Leak-Free Synthetic Text QA (for Forward / Reverse Interference Auditing)
# ---------------------------------------------------------------------------

def generate_text_audit_qa(n: int = 40, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    names = ["Kaelen Voss", "Mira Keln", "Toren Drax", "Velis Morn", "Soren Trel", "Zenia Sarn", "Lunis Bren", "Daren Galt"]
    orgs = ["Arden Labs", "Brelis Dynamics", "Calthor Systems", "Doven Foundry", "Elvar Holdings", "Falmor Robotics"]
    cities = ["Zurich", "Osaka", "Helsinki", "Toronto", "Lisbon", "Prague", "Seoul", "Vienna", "Dublin", "Munich", "Boston", "Oslo"]
    items = []
    for i in range(n):
        person = rng.choice(names)
        org = rng.choice(orgs)
        city = rng.choice(cities)
        if i % 2 == 0:
            ctx = f"Internal Memo #{1000+i}: {org}, headquartered in {city}, appointed {person} as Lead Auditor."
            q, a = f"In which city is {org} headquartered?", city
        else:
            holds = (i // 2) % 2 == 0
            verb = "holds" if holds else "does not hold"
            ctx = f"Governance Notice #{2000+i}: Under the revised {org} charter, {person} {verb} approval authority for capital expenditures."
            q, a = f"Does {person} hold approval authority for capital expenditures? Answer Yes or No.", ("Yes" if holds else "No")
        items.append({"context": ctx, "question": q, "answer": a})
    return items
