"""Stage-2 encoder factory checks using framework stubs (no PyTorch or GPU needed)."""

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class _Encoder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _encoder_class(name):
    return type(name, (_Encoder,), {})


def load_factory():
    model_stub = types.ModuleType('module.eeg_encoder.model')
    for name in ('EEGNet', 'EEGProject', 'TSConv', 'EEGTransformer', 'EEGLinear', 'EEGProjectWidth',
                 'EEGProjectTimeShared', 'TSConvTemporal'):
        setattr(model_stub, name, _encoder_class(name))
    atm_stub = types.ModuleType('module.eeg_encoder.atm.atm')
    atm_stub.ATMS = _encoder_class('ATMS')
    labram_stub = types.ModuleType('module.eeg_encoder.labram')
    labram_stub.LaBraMEncoder = _encoder_class('LaBraMEncoder')
    nn_stub = types.ModuleType('torch.nn')
    nn_stub.Module = object
    torch_stub = types.ModuleType('torch')
    torch_stub.nn = nn_stub
    stubs = {
        'torch': torch_stub, 'torch.nn': nn_stub,
        'module': types.ModuleType('module'),
        'module.eeg_encoder': types.ModuleType('module.eeg_encoder'),
        'module.eeg_encoder.atm': types.ModuleType('module.eeg_encoder.atm'),
        'module.eeg_encoder.atm.atm': atm_stub,
        'module.eeg_encoder.model': model_stub,
        'module.eeg_encoder.labram': labram_stub,
    }
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location('factory_under_test', ROOT / 'module/eeg_encoder/factory.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # LaBraM is imported lazily inside create_eeg_encoder; keep the stub reachable.
        module._labram_stub = labram_stub
    return module


def argparse_choices(path, flag):
    """Return the literal or named `choices` of an argparse flag in a source file."""
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and node.args[0].value == flag:
            for kw in node.keywords:
                if kw.arg == 'choices':
                    return ast.literal_eval(kw.value) if not isinstance(kw.value, ast.Name) else kw.value.id
    raise AssertionError(f'{flag} not found in {path}')


class Stage2EncoderFactoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = load_factory()

    def build(self, name, **kwargs):
        with patch.dict(sys.modules, {'module.eeg_encoder.labram': self.factory._labram_stub}):
            return self.factory.create_eeg_encoder(name, 1024, 250, 17, **kwargs)

    def test_stage2_accepts_every_stage1_encoder(self):
        stage1 = argparse_choices(ROOT / 'train.py', '--eeg_encoder_type')
        self.assertEqual(set(stage1), set(self.factory.EEG_ENCODER_TYPES))
        for script in ('train_recon.py', 'infer_recon.py', 'train_recon_diffusion.py', 'infer_recon_diffusion.py'):
            self.assertEqual(argparse_choices(ROOT / script, '--eeg_encoder_type'), 'EEG_ENCODER_TYPES', script)

    def test_constructor_arguments_match_train_py(self):
        width = self.build('ProjectWidth', mlp_hidden_dim=256)
        self.assertEqual(type(width).__name__, 'EEGProjectWidth')
        self.assertEqual(width.kwargs['hidden_dim'], 256)
        linear = self.build('Linear')
        self.assertEqual(type(linear).__name__, 'EEGLinear')
        self.assertNotIn('hidden_dim', linear.kwargs)
        channels = ['O1', 'Oz', 'O2']
        labram = self.build('LaBraM', channel_names=channels, labram_model_size='large')
        self.assertEqual(type(labram).__name__, 'LaBraMEncoder')
        self.assertEqual(labram.kwargs['channel_names'], channels)
        self.assertEqual(labram.kwargs['model_size'], 'large')
        with self.assertRaises(ValueError):
            self.build('LaBraM', channel_names=None)
        with self.assertRaises(ValueError):
            self.build('Unknown')

    def test_settings_come_from_stage1_config(self):
        cfg = {'eeg_encoder_type': 'ProjectWidth', 'mlp_hidden_dim': 512,
               'selected_channels': ['O1', 'O2'], 'labram_model_size': 'base'}
        out = self.factory.stage1_encoder_settings(cfg, 'ProjectWidth', ['O1', 'O2'], ['all'], 1024, 1536)
        self.assertEqual((out['high_dim'], out['low_dim']), (1024, 1536))
        self.assertEqual(out['encoder_kwargs']['mlp_hidden_dim'], 512)
        self.assertEqual(out['encoder_kwargs']['channel_names'], ['O1', 'O2'])
        widths = self.factory.stage1_encoder_settings(
            {'eeg_encoder_type': 'EEGProject', 'high_eeg_width': 1271, 'low_eeg_width': None},
            'EEGProject', [], ['C1', 'C2'], 1024, 1536)
        self.assertEqual((widths['high_dim'], widths['low_dim']), (1271, 1536))
        self.assertEqual(widths['encoder_kwargs']['channel_names'], ['C1', 'C2'])

    def test_temporal_controls_follow_stage1_config(self):
        cfg = {'eeg_encoder_type': 'EEGProject', 'eegproject_smoothing_window': 51}
        kwargs = self.factory.stage1_encoder_settings(cfg, 'EEGProject', [], ['C1'], 1024, 1536)['encoder_kwargs']
        smoothed = self.build('EEGProject', **kwargs)
        self.assertEqual(smoothed.kwargs['smoothing_window'], 51)
        self.assertEqual(self.build('EEGProject').kwargs['smoothing_window'], 1)
        shared = self.build('ProjectTimeShared', time_share_block=10)
        self.assertEqual(type(shared).__name__, 'EEGProjectTimeShared')
        self.assertEqual(shared.kwargs['share_block'], 10)
        tsconv = self.build('TSConvTemporal', tsconv_pool_window=5, tsconv_pool_stride=1)
        self.assertEqual(type(tsconv).__name__, 'TSConvTemporal')
        self.assertEqual((tsconv.kwargs['pool_window'], tsconv.kwargs['pool_stride'],
                          tsconv.kwargs['conv_kernel']), (5, 1, 25))

    def test_mismatch_with_stage1_is_rejected(self):
        with self.assertRaises(ValueError):
            self.factory.stage1_encoder_settings({'eeg_encoder_type': 'LaBraM'}, 'EEGProject', [], [], 1, 1)
        with self.assertRaises(ValueError):
            self.factory.stage1_encoder_settings(
                {'eeg_encoder_type': 'LaBraM', 'selected_channels': ['O1']}, 'LaBraM', ['O2'], [], 1, 1)


if __name__ == '__main__':
    unittest.main()
