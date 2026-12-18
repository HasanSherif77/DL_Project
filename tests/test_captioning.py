"""Vocabulary, caption decoders and beam search (offline, CPU)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.vocabulary import Vocabulary  # noqa: E402
from src.models.captioning import CaptionModel, build_caption_decoder, generate  # noqa: E402
from src.models.registry import build_encoder  # noqa: E402


def test_vocabulary_encode_decode():
    v = Vocabulary.build(["a red bird", "a red bird", "a blue bird", "rare"], min_freq=2)
    assert v.itos[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"] and "rare" not in v.stoi and "blue" not in v.stoi
    ids = v.encode("a red bird flies", max_len=3)
    assert ids[0] == v.bos_idx and ids[-1] == v.eos_idx and len(ids) == 5
    assert v.decode(ids + [v.stoi["red"]]) == "a red bird"           # stops at <eos>
    assert v.decode(v.encode("a blue bird")) == "a <unk> bird"


@pytest.mark.parametrize("decoder", ["lstm", "transformer"])
def test_caption_model_forward_and_generation(decoder):
    enc = build_encoder({"name": "scratch_resnet", "pretrained": False,
                         "scratch": {"widths": [8, 16], "blocks": [1, 1], "stem_channels": 8}})
    ccfg = {"decoder": decoder, "d_model": 16, "nhead": 2, "num_layers": 1, "ff_dim": 32, "embed_dim": 8,
            "hidden": 16, "attn_dim": 8, "max_len": 10}
    dec, d = build_caption_decoder(ccfg, vocab_size=12, pad_idx=0)
    model = CaptionModel(enc, dec, d)
    assert all(not p.requires_grad for p in model.encoder.parameters())   # encoder frozen
    model.train()
    assert not model.encoder.training                                     # frozen BatchNorm too
    x, tokens = torch.rand(3, 3, 32, 32), torch.randint(1, 12, (3, 7))
    assert model(x, tokens).shape == (3, 7, 12)
    for beam in (1, 3):
        seqs = generate(model, x, bos=1, eos=2, max_len=6, beam_size=beam)
        assert len(seqs) == 3 and all(len(s) <= 7 and 1 not in s and 0 not in s and 2 not in s for s in seqs)


def test_beam_search_finds_better_sequence_than_greedy():
    """Toy decoder where the greedy first word leads to a bad continuation."""
    class Toy(torch.nn.Module):
        def forward(self, memory, tokens):
            B, T = tokens.shape
            logits = torch.full((B, T, 5), -10.0)
            last = tokens[:, -1]
            for b in range(B):
                if T == 1:
                    logits[b, -1, 3], logits[b, -1, 4] = 0.0, -0.2           # 3 slightly better than 4
                elif last[b] == 3:
                    logits[b, -1, :] = 0.0                                    # after 3: everything uncertain
                elif last[b] == 4:
                    logits[b, -1, 2] = 5.0                                    # after 4: <eos> is certain
                else:
                    logits[b, -1, 2] = 5.0
            return logits

    class M(torch.nn.Module):
        decoder = Toy()

        def encode(self, x):
            return torch.zeros(x.shape[0], 1, 1)

    greedy = generate(M(), torch.zeros(1, 3, 4, 4), bos=1, eos=2, max_len=3, beam_size=1, banned=(0,))
    beam = generate(M(), torch.zeros(1, 3, 4, 4), bos=1, eos=2, max_len=3, beam_size=2, banned=(0,))
    assert greedy[0][0] == 3 and beam[0] == [4]
