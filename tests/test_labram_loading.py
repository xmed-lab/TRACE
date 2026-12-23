"""Exercise the real pretrained-loading method using in-memory framework stubs.

No checkpoint file, PyTorch installation, model training, or GPU is required.
"""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "module/eeg_encoder/labram/labram.py"


class TensorStub:
    def __init__(self, *shape):
        self.shape = tuple(shape)


class BackboneStub:
    def __init__(self):
        self.state = {
            "patch_embed.conv1.weight": TensorStub(8, 1, 1, 15),
            "blocks.0.attn.qkv.weight": TensorStub(600, 200),
            "pos_embed": TensorStub(1, 129, 200),
            "head.weight": TensorStub(1024, 200),
            "head.bias": TensorStub(1024),
        }
        self.load_calls = []

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state, strict=False):
        self.load_calls.append(dict(state))
        missing = [key for key in self.state if key not in state]
        unexpected = [key for key in state if key not in self.state]
        return missing, unexpected


def import_real_loader():
    """Stub only framework imports; execute the complete production module."""
    nn = types.ModuleType("torch.nn")
    nn.Module = object
    nn.GELU = type("GELU", (), {})
    nn.LayerNorm = type("LayerNorm", (), {})
    functional = types.ModuleType("torch.nn.functional")
    init = types.ModuleType("torch.nn.init")
    init.trunc_normal_ = lambda *args, **kwargs: None
    nn.functional = functional
    nn.init = init
    torch = types.ModuleType("torch")
    torch.nn = nn
    torch.is_tensor = lambda value: isinstance(value, TensorStub)
    torch.jit = types.SimpleNamespace(ignore=lambda fn: fn)
    einops = types.ModuleType("einops")
    einops.rearrange = lambda *args, **kwargs: None
    modules = {"torch": torch, "torch.nn": nn, "torch.nn.functional": functional,
               "torch.nn.init": init, "einops": einops}
    spec = importlib.util.spec_from_file_location("labram_loading_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class LaBraMLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = import_real_loader()

    def setUp(self):
        self.encoder = object.__new__(self.module.LaBraMEncoder)
        self.encoder.backbone = BackboneStub()

    def load(self, checkpoint):
        # The path is an inert label: torch.load returns only this memory object.
        with patch.object(self.module.torch, "load", return_value=checkpoint, create=True), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.encoder.load_pretrained("in-memory-only.pth")

    def test_rejects_missing_backbone_before_loading(self):
        state = self.encoder.backbone.state_dict()
        del state["blocks.0.attn.qkv.weight"]
        with self.assertRaisesRegex(ValueError, "blocks.0.attn.qkv.weight"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_backbone_shape_mismatch_before_loading(self):
        state = self.encoder.backbone.state_dict()
        state["pos_embed"] = TensorStub(1, 129, 400)
        with self.assertRaisesRegex(ValueError, "pos_embed"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_unexpected_keys_even_with_complete_backbone(self):
        state = self.encoder.backbone.state_dict()
        state["teacher.unrelated.weight"] = TensorStub(2, 2)
        with self.assertRaisesRegex(ValueError, "teacher.unrelated.weight"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_ambiguous_model_and_module_containers(self):
        state = self.encoder.backbone.state_dict()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.load({"model": state, "module": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_colliding_prefixed_and_unprefixed_keys(self):
        state = self.encoder.backbone.state_dict()
        state["student.pos_embed"] = TensorStub(1, 129, 200)
        with self.assertRaisesRegex(ValueError, "duplicate.*pos_embed"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_keys_that_only_contain_ignored_buffer_name(self):
        state = self.encoder.backbone.state_dict()
        state["unexpected_relative_position_index_weight"] = TensorStub(2)
        with self.assertRaisesRegex(ValueError, "unexpected_relative_position_index_weight"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_rejects_non_tensor_head_before_loading(self):
        state = self.encoder.backbone.state_dict()
        state["head.weight"] = {"shape": [1024, 200]}
        with self.assertRaisesRegex(ValueError, "head.weight"):
            self.load({"model": state})
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_loads_model_and_module_student_weights_with_new_head(self):
        for container in ("model", "module"):
            with self.subTest(container=container):
                self.encoder.backbone = BackboneStub()
                state = self.encoder.backbone.state_dict()
                state["head.weight"] = TensorStub(1000, 200)
                state["head.bias"] = TensorStub(1000)
                state["blocks.0.attn.relative_position_index"] = TensorStub(17, 17)
                prefixed = {"student." + key: value for key, value in state.items()}
                missing, unexpected = self.load({container: prefixed, "epoch": 100})
                self.assertEqual(set(missing), {"head.weight", "head.bias"})
                self.assertEqual(unexpected, [])
                loaded = self.encoder.backbone.load_calls[0]
                self.assertEqual(set(loaded), {"patch_embed.conv1.weight", "blocks.0.attn.qkv.weight", "pos_embed"})
                self.assertIs(loaded["pos_embed"], state["pos_embed"])

    def test_loads_complete_flat_state_dict(self):
        state = self.encoder.backbone.state_dict()
        missing, unexpected = self.load(state)
        self.assertEqual((missing, unexpected), ([], []))
        self.assertEqual(self.encoder.backbone.load_calls[0], state)

    def official_pretraining(self):
        self.encoder.backbone.state['fc_norm.weight'] = TensorStub(200)
        self.encoder.backbone.state['fc_norm.bias'] = TensorStub(200)
        state = {'student.' + k: v for k, v in self.encoder.backbone.state_dict().items()
                 if not k.startswith(('head.', 'fc_norm.'))}
        state.update({'student.mask_token': TensorStub(1, 1, 200),
                      'student.norm.weight': TensorStub(200), 'student.norm.bias': TensorStub(200),
                      'student.lm_head.weight': TensorStub(8192, 200), 'student.lm_head.bias': TensorStub(8192),
                      'lm_head.weight': TensorStub(8192, 200), 'lm_head.bias': TensorStub(8192),
                      'projection_head.0.weight': TensorStub(200, 200), 'projection_head.0.bias': TensorStub(200),
                      'logit_scale': TensorStub()})
        return {'model': state}

    def test_official_auxiliary_heads_and_new_pool_norm_are_explicit(self):
        checkpoint = self.official_pretraining()
        missing, unexpected = self.load(checkpoint)
        self.assertEqual(set(missing), {'head.weight', 'head.bias'})
        self.assertEqual(unexpected, [])
        loaded = self.encoder.backbone.load_calls[0]
        self.assertIs(loaded['fc_norm.weight'], self.encoder.backbone.state['fc_norm.weight'])
        self.assertEqual(self.encoder.pretrained_loading_report['initialized_keys'], ['fc_norm.weight', 'fc_norm.bias'])
        self.assertNotIn('lm_head.weight', loaded)

    def test_official_format_still_rejects_missing_transformer(self):
        checkpoint = self.official_pretraining()
        del checkpoint['model']['student.blocks.0.attn.qkv.weight']
        with self.assertRaisesRegex(ValueError, 'blocks.0.attn.qkv.weight'):
            self.load(checkpoint)
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_flat_checkpoint_cannot_silently_omit_pool_norm(self):
        self.encoder.backbone.state['fc_norm.weight'] = TensorStub(200)
        state = self.encoder.backbone.state_dict()
        del state['fc_norm.weight']
        with self.assertRaisesRegex(ValueError, 'fc_norm.weight'):
            self.load({'model': state})

    def test_allows_only_explicit_head_keys_to_be_absent(self):
        state = self.encoder.backbone.state_dict()
        del state["head.weight"]
        del state["head.bias"]
        missing, unexpected = self.load({"model": state})
        self.assertEqual(set(missing), {"head.weight", "head.bias"})
        self.assertEqual(unexpected, [])

    def test_rejects_empty_unknown_containers_and_prefixes(self):
        state = self.encoder.backbone.state_dict()
        invalid = [None, [], {}, {"model": {}}, {"model": []},
                   {"state_dict": state},
                   {"model": {"module." + key: value for key, value in state.items()}},
                   {"model": {"teacher." + key: value for key, value in state.items()}},
                   {"model": {1: TensorStub(2)}}]
        for checkpoint in invalid:
            with self.subTest(checkpoint=checkpoint), self.assertRaises(ValueError):
                self.load(checkpoint)
        self.assertEqual(self.encoder.backbone.load_calls, [])

    def test_does_not_accept_unexpected_loading_result(self):
        state = self.encoder.backbone.state_dict()
        with patch.object(self.encoder.backbone, "load_state_dict",
                          return_value=(["pos_embed"], [])), \
                self.assertRaisesRegex(RuntimeError, "pos_embed"):
            self.load({"model": state})


if __name__ == "__main__":
    unittest.main()
