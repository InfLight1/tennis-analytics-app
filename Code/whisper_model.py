"""Whisper (large-v3-turbo, OpenAI, MIT licence) in plain torch, only as much as score_calls needs: how likely is this text as the
only thing said in this sound? Weights: one file made by Training/pack_whisper.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

START = [50258, 50259, 50360, 50364]                # start, English, write down, no time stamps
END = 50257
SAMPLES = 480000                                    # it always hears 30 s; the rest is silence


class Attention(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.query, self.key = nn.Linear(size, size), nn.Linear(size, size, bias=False)
        self.value, self.out = nn.Linear(size, size), nn.Linear(size, size)

    def forward(self, x, to=None, only_before=False):
        to = x if to is None else to
        split = lambda v: v.view(*v.shape[:2], self.heads, -1).transpose(1, 2)
        k, v = (part.expand(len(x), -1, -1, -1) for part in (split(self.key(to)), split(self.value(to))))
        y = F.scaled_dot_product_attention(split(self.query(x)), k, v, is_causal=only_before)
        return self.out(y.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, size, heads, writes):
        super().__init__()
        self.writes = writes
        self.attn, self.attn_ln = Attention(size, heads), nn.LayerNorm(size)
        if writes:
            self.cross_attn, self.cross_attn_ln = Attention(size, heads), nn.LayerNorm(size)
        self.mlp, self.mlp_ln = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size)), nn.LayerNorm(size)

    def forward(self, x, sound=None):
        x = x + self.attn(self.attn_ln(x), only_before=self.writes)
        if self.writes:
            x = x + self.cross_attn(self.cross_attn_ln(x), sound)
        return x + self.mlp(self.mlp_ln(x))


class Whisper(nn.Module):
    def __init__(self, s):
        """s: the sizes in the weights file."""
        super().__init__()
        size, heads = s["n_audio_state"], s["n_audio_head"]
        self.register_buffer("pitches", torch.empty(s["n_mels"], 201))
        self.encoder = nn.ModuleDict(dict(
            conv1=nn.Conv1d(s["n_mels"], size, 3, padding=1), conv2=nn.Conv1d(size, size, 3, stride=2, padding=1),
            blocks=nn.ModuleList(Block(size, heads, False) for _ in range(s["n_audio_layer"])), ln_post=nn.LayerNorm(size)))
        self.encoder.register_parameter("positional_embedding", nn.Parameter(torch.empty(s["n_audio_ctx"], size)))
        self.decoder = nn.ModuleDict(dict(
            token_embedding=nn.Embedding(s["n_vocab"], size),
            blocks=nn.ModuleList(Block(size, heads, True) for _ in range(s["n_text_layer"])), ln=nn.LayerNorm(size)))
        self.decoder.register_parameter("positional_embedding", nn.Parameter(torch.empty(s["n_text_ctx"], size)))

    def hear(self, x):
        """(pieces, samples at 16 kHz) -> what the writing half listens to"""
        x = F.pad(x, (0, SAMPLES - x.shape[1]))
        power = torch.stft(x, 400, 160, window=torch.hann_window(400, device=x.device), return_complex=True)[..., :-1].abs() ** 2
        loud = (self.pitches.float() @ power).clamp(min=1e-10).log10()
        loud = (torch.maximum(loud, loud.amax((1, 2), keepdim=True) - 8) + 4) / 4
        e = self.encoder
        x = F.gelu(e["conv2"](F.gelu(e["conv1"](loud.to(e.positional_embedding.dtype))))).transpose(1, 2) + e.positional_embedding
        for block in e["blocks"]:
            x = block(x)
        return e["ln_post"](x)

    def write(self, tokens, sound):
        """How likely each next token is, for texts that all go with one piece of sound"""
        d = self.decoder
        x = d["token_embedding"](tokens) + d.positional_embedding[:tokens.shape[1]]
        for block in d["blocks"]:
            x = block(x, sound)
        return d["ln"](x) @ d["token_embedding"].weight.T


def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = Whisper(saved["sizes"])
    model.load_state_dict(saved["weights"], assign=True)
    return (model.half() if device == "cuda" else model.float()).eval().to(device)


@torch.no_grad()
def fit(model, pieces, texts):
    """pieces: (n, samples). texts: lists of tokens. -> (n, texts) log likelihood of each text as the only thing said"""
    device, longest = model.pitches.device, max(map(len, texts))
    tokens = torch.full((len(texts), len(START) + longest), END, device=device)
    real = torch.zeros((len(texts), longest), device=device)
    for i, t in enumerate(texts):
        tokens[i, :len(START) + len(t)] = torch.tensor(START + list(t))
        real[i, :len(t)] = 1
    out = []
    for sound in model.hear(pieces.float().to(device)):
        likely = model.write(tokens[:, :-1], sound[None]).float().log_softmax(-1)[:, len(START) - 1:]
        out.append((likely.gather(2, tokens[:, len(START):, None])[..., 0] * real).sum(1))
    return torch.stack(out).cpu().numpy()
