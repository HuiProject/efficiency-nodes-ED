import sys
from pathlib import Path
import unittest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PLUGIN_ROOT.parents[1]
for path in (PLUGIN_ROOT, COMFY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from efficiency_nodes_ED import KSampler_ED  # noqa: E402


class TestKSamplerEDMaskDetailerSettings(unittest.TestCase):
    def test_missing_or_empty_workflow_metadata_uses_defaults(self):
        cases = (
            None,
            {},
            {"workflow": {}},
            {"workflow": {"nodes": []}},
            {"workflow": {"nodes": [{"id": 1, "properties": {}}]}},
            {"workflow": {"nodes": [{"id": 14}]}},
        )
        for extra_pnginfo in cases:
            with self.subTest(extra_pnginfo=extra_pnginfo):
                properties, vae_decode = KSampler_ED.extract_mask_detailer_settings(
                    extra_pnginfo, 14
                )
                self.assertFalse(properties["mask_detailer_mode"])
                self.assertFalse(properties["tiled_vae"])
                self.assertEqual(vae_decode, "true")

    def test_matching_node_properties_are_read(self):
        extra_pnginfo = {
            "workflow": {
                "nodes": [
                    {"id": 1, "properties": {"Use tiled VAE decode": False}},
                    {
                        "id": 14,
                        "properties": {
                            "MaskDetailer mode": True,
                            "(MaskDetailer) drop size": 7,
                            "(MaskDetailer) cycle": 2,
                            "(MaskDetailer) inpaint model enable": True,
                            "(MaskDetailer) noise mask feather": 30,
                            "Use tiled VAE decode": True,
                        },
                    },
                ]
            }
        }
        properties, vae_decode = KSampler_ED.extract_mask_detailer_settings(
            extra_pnginfo, 14
        )
        self.assertTrue(properties["mask_detailer_mode"])
        self.assertEqual(properties["drop_size"], 7)
        self.assertEqual(properties["cycle"], 2)
        self.assertTrue(properties["inpaint_model"])
        self.assertEqual(properties["noise_mask_feather"], 30)
        self.assertTrue(properties["tiled_vae"])
        self.assertEqual(vae_decode, "true (tiled)")


if __name__ == "__main__":
    unittest.main()
