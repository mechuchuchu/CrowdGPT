"""The coordinator consumes the model's flat parameters in registration order."""

import unittest
from unittest import mock

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

import client


class ModelLayout(unittest.TestCase):
    def test_tied_and_untied_flat_layout(self):
        for tied in (True, False):
            with (
                self.subTest(tied=tied),
                torch.random.fork_rng(devices=[]),
                mock.patch.multiple(
                    client,
                    DIM=8,
                    N_LAYERS=1,
                    N_HEADS=2,
                    HEAD_DIM=4,
                    N_KV_HEADS=1,
                    MLP_HIDDEN=12,
                    VOCAB_SIZE=16,
                    ENG_NUM_BUCKETS=32,
                    MAX_SEQ_LEN=8,
                    ENGRAM_ACTIVE=True,
                ),
                mock.patch.dict(client.MODEL_CONFIG, weightTying=tied),
            ):
                torch.manual_seed(23)
                model = client.SotaGPT("CPU", torch.device("cpu"), gpu_layers=0, sl=4, u8_override=False)
                expected = [
                    ("wte.weight", (16, 8)),
                    ("engram.table.weight", (32, 8)),
                    ("blocks.0.ln_1.weight", (8,)),
                    ("blocks.0.ln_1.bias", (8,)),
                    ("blocks.0.attn.wq.weight", (8, 8)),
                    ("blocks.0.attn.wk.weight", (4, 8)),
                    ("blocks.0.attn.wv.weight", (4, 8)),
                    ("blocks.0.attn.wo.weight", (8, 8)),
                    ("blocks.0.ln_2.weight", (8,)),
                    ("blocks.0.ln_2.bias", (8,)),
                    ("blocks.0.mlp.w1.weight", (12, 8)),
                    ("blocks.0.mlp.w2.weight", (12, 8)),
                    ("blocks.0.mlp.w3.weight", (8, 12)),
                    ("ln_f.weight", (8,)),
                    ("ln_f.bias", (8,)),
                    ("lm_head.weight", (16, 8)),
                ]
                buffers = ["freqs_cos_main", "freqs_sin_main", "freqs_cos_cpu", "freqs_sin_cpu"]
                state = model.state_dict()
                self.assertEqual(list(state), buffers + [name for name, _ in expected])
                for name in buffers:
                    self.assertEqual(tuple(state[name].shape), (1, 1, 8, 4))
                self.assertTrue(all(t.dtype == torch.float32 for t in state.values()))
                self.assertEqual(model.wte.weight is model.lm_head.weight, tied)
                params = list(model.named_parameters())
                self.assertEqual(
                    [(n, tuple(t.shape)) for n, t in params], expected[:-1] if tied else expected
                )
                engram = model.engram.table.weight.detach().clone()
                base = [p for name, p in params if not name.startswith("engram.")]
                weights = torch.arange(sum(p.numel() for p in base), dtype=torch.float32) / 1000
                model.load_base_weights(weights)
                self.assertTrue(torch.equal(torch.cat([p.flatten() for p in base]), weights))
                self.assertTrue(torch.equal(model.engram.table.weight, engram))
                tokens = torch.tensor([[1, 4, 7, 2]])
                eager = model(tokens, use_ckpt=False)
                recomputed = model(tokens, use_ckpt=True)
                torch.testing.assert_close(eager, recomputed, rtol=0, atol=0)
                self.assertEqual(tuple(eager.shape), (1, 4, 16))
                recomputed.sum().backward()
                self.assertTrue(model.engram.table.weight.grad.is_sparse)
