"""Runs the infer task from its composed config, without mocks."""

import json

import torch

from dnanet.tasks import infer
from tests.conftest import HID_DIR
from tests.synthetic import compose_config
from dnanet.models.unet import UNet


def test_infer_task_writes_results(tmp_path):
    checkpoint = tmp_path / 'model.ckpt'
    network = UNet(depth=1, kernel_size=(3, 3), num_filters=2)
    torch.save({'state_dict': network.state_dict()}, checkpoint)
    infer.run(
        compose_config(
            'task=infer',
            f'checkpoint="{checkpoint}"',
            f'output_dir={tmp_path}',
            f'hid_profiles=[["{HID_DIR / "1A2_A01_01.hid"}"]]',
            'device=cpu',
        )
    )
    results = json.loads((tmp_path / 'inference_results.json').read_text())
    assert [profile['sample'] for profile in results['profiles']] == ['1A2_A01_01']
