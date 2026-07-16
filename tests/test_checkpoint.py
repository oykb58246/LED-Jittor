import numpy as np
import jittor as jt

from models.repnr import RepNRUNet
from utils.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_round_trip_restores_csa_list_parameters(tmp_path) -> None:
    model = RepNRUNet(channels=2, branch_num=2, use_aux=True)
    parameter = model.conv1_1.align_weights[0]
    expected = np.full(parameter.shape, 3.0, dtype=np.float32)
    parameter.assign(jt.array(expected))

    checkpoint = tmp_path / "repnr.pkl"
    save_checkpoint(model, checkpoint)
    parameter.assign(jt.zeros(parameter.shape))

    load_checkpoint(model, checkpoint)

    np.testing.assert_allclose(parameter.numpy(), expected)


def test_checkpoint_materializes_parameters_before_serialization(tmp_path) -> None:
    model = RepNRUNet(channels=2, branch_num=2, use_aux=True)
    checkpoint = tmp_path / "materialized.pkl"

    save_checkpoint(model, checkpoint)
    saved = jt.load(str(checkpoint))

    assert saved
    assert all(isinstance(value, np.ndarray) for value in saved.values())
