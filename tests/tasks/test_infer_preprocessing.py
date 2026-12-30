"""Inference on real HID files must preprocess its input the way the model was trained."""

import numpy as np
import pytest
from omegaconf import OmegaConf
from hydra.utils import instantiate

from dnanet.infer import InferencePipeline
from dnanet.tasks import infer, train
from tests.conftest import HID_DIR
from tests.synthetic import TINY_RUN, SyntheticProfiles, compose_config
from dnanet.data.image import HIDImage
from dnanet.models.unet import UNet
from dnanet.data.strategies import PowerPlexFusion6CStrategy
from dnanet.evaluation.allele_caller import NearestBasePairCaller


PROFILE = HID_DIR / '1A2_A01_01.hid'
LADDER = HID_DIR / 'Ladder_G03_21.hid'
SCALED_CLASSIC = (
    'model.data_transform.log_scale=true',
    'model.data_transform.max_rfu=33000',
    'data.dataset.baseline_method=classic',
)


@pytest.fixture
def seen(monkeypatch):
    """The model input and the signal used for allele calling, per profile."""
    seen = {'input': [], 'calling': []}
    forward, call_alleles = UNet.forward, NearestBasePairCaller.call_alleles

    def spy_forward(self, x):
        seen['input'].append(x.detach().cpu().numpy()[0])
        return forward(self, x)

    def spy_calling(self, *args, **kwargs):
        seen['calling'].append(kwargs['signal_image'].copy())
        return call_alleles(self, *args, **kwargs)

    monkeypatch.setattr(UNet, 'forward', spy_forward)
    monkeypatch.setattr(NearestBasePairCaller, 'call_alleles', spy_calling)
    return seen


def _train(output_dir, *overrides):
    cfg = compose_config(f'output_dir={output_dir}', *TINY_RUN, *overrides)
    train.run(cfg, SyntheticProfiles(transform=instantiate(cfg.model.data_transform)))
    return next((output_dir / 'checkpoints').glob('*.ckpt'))


def _infer(checkpoint, output_dir, seen, *overrides):
    """Run the infer task on a real profile and return the (model input, calling signal)."""
    for values in seen.values():
        values.clear()
    infer.run(
        compose_config(
            'task=infer',
            f'checkpoint="{checkpoint}"',
            f'output_dir={output_dir}',
            f'hid_profiles=[["{PROFILE}","{LADDER}"]]',
            'device=cpu',
            *overrides,
        )
    )
    assert (output_dir / 'inference_results.json').exists()
    (model_input,), (signal,) = seen['input'], seen['calling']
    return model_input, signal


def _signal(**kwargs):
    return HIDImage(PROFILE, PowerPlexFusion6CStrategy(), **kwargs).data


def _scaled(signal, log_scale=True, max_rfu=33000):
    x = signal.astype(np.float64)
    if log_scale:
        x = np.log1p(np.clip(x, 0, max_rfu))
        return x / np.log1p(max_rfu) if max_rfu else x
    return np.clip(x / max_rfu, 0, 1) if max_rfu else x


def _edit_config(checkpoint, edit):
    path = checkpoint.parent.parent / 'config.yaml'
    config = OmegaConf.load(path)
    edit(config)
    OmegaConf.save(config, path)


def test_input_follows_the_training_config(tmp_path, seen):
    checkpoint = _train(tmp_path / 'train', *SCALED_CLASSIC)
    model_input, signal = _infer(checkpoint, tmp_path / 'infer', seen)
    classic = _signal(baseline_method='classic')
    assert not np.array_equal(classic, _signal())
    np.testing.assert_allclose(model_input, _scaled(classic), rtol=1e-5)
    # Alleles are called, with their heights, on the unscaled signal.
    np.testing.assert_array_equal(signal, classic)


@pytest.mark.parametrize('layout', ['released', 'old config'])
def test_defaults_keep_feeding_raw_rfu(tmp_path, seen, layout):
    checkpoint = _train(tmp_path / 'train', 'data.dataset.data_loading_strategy=raw')
    if layout == 'released':
        checkpoint = checkpoint.rename(tmp_path / 'train' / 'model.ckpt')
    else:
        # As written before the options existed, when training read 'superior'
        # data whatever data_loading_strategy was configured.
        def edit(config):
            del config.data.dataset.baseline_method
            del config.model.data_transform.log_scale
            del config.model.data_transform.max_rfu

        _edit_config(checkpoint, edit)
    model_input, signal = _infer(checkpoint, tmp_path / 'infer', seen)
    np.testing.assert_array_equal(model_input, _signal().astype(np.float32))
    np.testing.assert_array_equal(signal, _signal())


@pytest.mark.parametrize(
    ('overrides', 'loading', 'scaling'),
    [
        (['log_scale=false'], {'baseline_method': 'classic'}, (False, 33000)),
        (['max_rfu=0'], {'baseline_method': 'classic'}, (True, None)),
        (['baseline_method=superior'], {}, (True, 33000)),
        (['data_loading_strategy=raw'], {'data_loading_strategy': 'raw'}, (True, 33000)),
    ],
)
def test_explicit_options_win(tmp_path, seen, overrides, loading, scaling):
    checkpoint = _train(tmp_path / 'train', *SCALED_CLASSIC)
    model_input, _ = _infer(checkpoint, tmp_path / 'infer', seen, *overrides)
    np.testing.assert_allclose(model_input, _scaled(_signal(**loading), *scaling), rtol=1e-5)


def test_concatenated_training_data(tmp_path):
    """Datasets that agree define the option; otherwise it has to be given."""
    scaling = PowerPlexFusion6CStrategy()
    options = ('data=concat', 'data.dataset_1.dataset.baseline_method=classic')
    checkpoint = _train(
        tmp_path / 'same', *options, 'data.dataset_2.dataset.baseline_method=classic'
    )
    pipeline = InferencePipeline(checkpoint, scaling, 'cpu')
    assert pipeline.preprocessing.baseline_method == 'classic'

    checkpoint = _train(tmp_path / 'different', *options)
    with pytest.raises(ValueError, match='different values for baseline_method'):
        InferencePipeline(checkpoint, scaling, 'cpu')
    pipeline = InferencePipeline(checkpoint, scaling, 'cpu', baseline_method='enhanced')
    assert pipeline.preprocessing.baseline_method == 'enhanced'


def test_warns_when_the_preprocessing_cannot_be_derived(tmp_path, caplog):
    scaling = PowerPlexFusion6CStrategy()
    checkpoint = _train(tmp_path / 'train')
    _edit_config(
        checkpoint, lambda config: config.model.data_transform.update(_target_='external.Transform')
    )
    InferencePipeline(checkpoint, scaling, 'cpu')
    warnings = [record.message for record in caplog.records if record.levelname == 'WARNING']
    assert any('external.Transform, which inference does not apply' in w for w in warnings)

    moved = checkpoint.rename(tmp_path / 'train' / 'model.ckpt')
    InferencePipeline(moved, scaling, 'cpu')
    warnings = [record.message for record in caplog.records if record.levelname == 'WARNING']
    assert any('No training config at' in w for w in warnings)


def test_unknown_baseline_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown baseline method'):
        InferencePipeline(
            tmp_path / 'x.ckpt', PowerPlexFusion6CStrategy(), 'cpu', baseline_method='nope'
        )
