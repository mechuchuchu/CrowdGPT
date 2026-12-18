import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the worker's TorchAO dependency")
class UpdateCodecTest(unittest.TestCase):
    def test_vector_precision_and_parameter_order(self):
        import torch

        from crowdgpt_worker.nvfp4 import pack, pack_update, unpack_update

        shapes = [(2,), (2, 3), (1,), (2, 2)]
        vectors = torch.tensor([0.1, -0.0037, 0.000000123], dtype=torch.float32)
        matrices = torch.linspace(-1.2, 1.2, 10)
        matrix_packet = pack(matrices)
        self.assertFalse(torch.equal(vectors, vectors.bfloat16().float()))

        for precision, dtype, width in (("bf16", torch.bfloat16, 2), ("fp32", torch.float32, 4)):
            with self.subTest(precision=precision):
                packet = pack_update(matrices, vectors, precision)
                self.assertEqual(packet[:len(matrix_packet)], matrix_packet)
                self.assertEqual(len(packet), len(matrix_packet) + width * len(vectors))

                decoded = unpack_update(packet, shapes, precision)
                torch.testing.assert_close(
                    decoded[[0, 1, 8]], vectors.to(dtype).float(), rtol=0, atol=0
                )
                with self.assertRaisesRegex(ValueError, "mixed packet length"):
                    unpack_update(packet[:-1], shapes, precision)


if __name__ == "__main__":
    unittest.main()
