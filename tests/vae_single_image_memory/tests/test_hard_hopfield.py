import json
from pathlib import Path
import unittest

import torch

from hflayers.modern import ModernHopfield
from tests.vae_single_image_memory.hard_hopfield import HardModernHopfield


class HardReadoutTests(unittest.TestCase):
    def test_paired_readouts(self):
        torch.manual_seed(13)
        for separate in (True, False):
            for projection in ("identity", "block_diagonal"):
                kwargs = dict(separate_projections=separate, value_projection=projection,
                              value_block_size=4, beta=1.5)
                soft = ModernHopfield(8, 4, 6, **kwargs)
                hard = HardModernHopfield(8, 4, 6, **kwargs)
                hard.load_state_dict(soft.state_dict())
                cues = torch.randn(2, 5, 8)
                for shape in ((3, 8), (2, 3, 8)):
                    keys, values = torch.randn(shape), torch.randn(shape)
                    mix, a = soft(cues, keys, True, values=values)
                    chosen, b = hard(cues, keys, True, values=values)
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    torch.testing.assert_close(mix, a @ values)
                    expected = values.expand(2, 3, 8)[torch.arange(2)[:, None], a.argmax(-1)]
                    torch.testing.assert_close(chosen, expected)
                    self.assertFalse(torch.allclose(mix, chosen))

    def test_ties_select_first(self):
        layer = HardModernHopfield(4)
        values = torch.randn(3, 4)
        output = layer(torch.randn(2, 4), torch.ones_like(values), values=values)
        torch.testing.assert_close(output, values[0].expand(2, 4))

    def test_notebook_embeds_same_layer(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "compare_soft_hard_2seed.ipynb").read_text())["cells"]
        layer = next(c for c in cells if c["id"] == "layer")
        self.assertEqual("".join(layer["source"]), (root / "hard_hopfield.py").read_text().strip())
