"""Pack Whisper's weights for score_calls: python Training/pack_whisper.py <ggml-large-v3-turbo.bin> <out.pt>

The .bin is the file whisper.cpp uses (https://huggingface.co/ggerganov/whisper.cpp, MIT licence)."""
import struct
import sys

import numpy as np
import torch

NAMES = "n_vocab n_audio_ctx n_audio_state n_audio_head n_audio_layer n_text_ctx n_text_state n_text_head n_text_layer n_mels".split()


def pack(source, out):
    with open(source, "rb") as f:
        ints = lambda n: struct.unpack(f"<{n}i", f.read(4 * n))
        if ints(1)[0] != 0x67676D6C:
            raise SystemExit(f"{source} is not a whisper.cpp model")
        sizes = dict(zip(NAMES, ints(11)))
        a, b = ints(2)
        weights = {"pitches": torch.from_numpy(np.frombuffer(f.read(4 * a * b), np.float32).reshape(a, b).copy())}
        for _ in range(ints(1)[0]):                      # the words: score_calls already has the ones it needs
            f.read(ints(1)[0])
        while len(head := f.read(12)) == 12:
            dims, length, kind = struct.unpack("<3i", head)
            shape = ints(dims)[::-1]
            name = f.read(length).decode()
            v = np.frombuffer(f.read(int(np.prod(shape)) * (2 if kind else 4)), np.float16 if kind else np.float32)
            v = torch.from_numpy(v.copy()).reshape(shape).half()
            weights[name] = v.squeeze(-1) if name.endswith("bias") else v
    torch.save(dict(sizes=sizes, weights=weights), out)
    print(f"{len(weights)} tables -> {out}")


if __name__ == "__main__":
    pack(*sys.argv[1:3])
