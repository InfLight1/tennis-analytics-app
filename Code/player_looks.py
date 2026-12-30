"""What every player looks like, eight times a second, as 128 numbers each, for play_judge.

A general picture model (DINOv2 small by Meta, Apache 2.0) turns the picture of a player into 768 numbers and
play_judge.npz squeezes them into 128. It runs inside the detection step, which has the frames and the boxes in hand.
Nothing in it knows people: the numbers say how somebody stands and moves.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import play_judge

PICTURE = 168                    # pixels a side, twelve patches of 14
ROOM = 0.8                       # half a picture's side, in box heights
WIDE = 1.2                       # a box wider than this share of its height counts as taller
BATCH = 256
COLOUR = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _Block(nn.Module):
    def __init__(self, wide, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(wide, eps=1e-6), nn.LayerNorm(wide, eps=1e-6)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(wide, 3 * wide), proj=nn.Linear(wide, wide)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(wide, 4 * wide), fc2=nn.Linear(4 * wide, wide)))
        self.ls1, self.ls2 = (nn.ParameterDict(dict(gamma=nn.Parameter(torch.ones(wide)))) for _ in range(2))

    def forward(self, x):
        n, tokens, wide = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).reshape(n, tokens, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        looked = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, tokens, wide)
        x = x + self.ls1["gamma"] * self.attn["proj"](looked)
        return x + self.ls2["gamma"] * self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class PictureModel(nn.Module):
    """DINOv2 ViT-S/14 with the names of its published weights -> (pictures, 768): the picture's token, the mean of the patches."""

    def __init__(self, wide=384, depth=12, heads=6, grid=37):
        super().__init__()
        self.grid = grid
        self.cls_token = nn.Parameter(torch.zeros(1, 1, wide))
        self.mask_token = nn.Parameter(torch.zeros(1, wide))                  # not used, but in the published file
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid * grid, wide))
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, wide, 14, 14)))
        self.blocks = nn.ModuleList(_Block(wide, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(wide, eps=1e-6)

    def forward(self, x):
        side = x.shape[-1] // 14
        places = self.pos_embed[:, 1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2).float()
        places = F.interpolate(places, size=(side, side), mode="bicubic", antialias=True).to(x.dtype).flatten(2).transpose(1, 2)
        x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2) + places
        x = torch.cat([(self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1), x], 1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].mean(1)], 1)


def picture(frame, x1, y1, x2, y2):
    """The player in the middle of a square a bit bigger than the box."""
    tall = max(y2 - y1, (x2 - x1) * WIDE, 20)
    s = PICTURE / (2 * ROOM * tall)
    move = np.float32([[s, 0, PICTURE / 2 - (x1 + x2) / 2 * s], [0, s, PICTURE / 2 - (y1 + y2) / 2 * s]])
    return cv2.warpAffine(frame, move, (PICTURE, PICTURE), flags=cv2.INTER_AREA)


class Looks:
    """Collects the players' pictures during detection. fps: the video's; weights: the published file."""

    def __init__(self, weights, fps):
        self.fps = fps
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PictureModel()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.type = torch.float16 if self.device == "cuda" else torch.float32
        self.model = model.eval().to(self.device, self.type)
        self.colour = [torch.tensor(c, device=self.device).view(1, 3, 1, 1) for c in COLOUR]
        self.waiting, self.who, self.found = [], [], []

    def add(self, frame, frame_num, boxes, track_ids):
        """boxes: x1, y1, x2, y2 in the frame's pixels"""
        if not play_judge.is_moment(frame_num, self.fps):
            return
        for box, track_id in zip(boxes, track_ids):
            self.waiting.append(picture(frame, *box))
            self.who.append((frame_num, track_id))
        if len(self.waiting) >= BATCH:
            self._look()

    def _look(self):
        if not self.waiting:
            return
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(self.waiting)[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
            numbers = self.model(((x - self.colour[0]) / self.colour[1]).to(self.type)).float().cpu().numpy()
        self.found.append(play_judge.squeeze(numbers).astype(np.float16))
        self.waiting.clear()

    def table(self):
        """dict(frame, track_id, looks), one row per player and moment"""
        self._look()
        who = np.array(self.who, int).reshape(-1, 2)
        looks = np.concatenate(self.found) if self.found else np.zeros((0, play_judge.NUMBERS), np.float16)
        return dict(frame=who[:, 0], track_id=who[:, 1], looks=looks)
