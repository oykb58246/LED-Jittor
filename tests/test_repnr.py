import numpy as np
import jittor as jt

from models.repnr import RepNRConv2d, RepNRUNet


def test_omnr_branch_is_zero_initialized() -> None:
    jt.flags.use_cuda = 0
    layer = RepNRConv2d(4, 6, 3, padding=1, branch_num=5, use_aux=True)
    np.testing.assert_array_equal(layer.aux.weight.numpy(), 0.0)
    np.testing.assert_array_equal(layer.aux.bias.numpy(), 0.0)


def test_csa_selects_the_requested_virtual_camera_branch() -> None:
    jt.flags.use_cuda = 0
    layer = RepNRConv2d(1, 1, 1, branch_num=2, use_aux=False)
    layer.main.weight.assign(jt.ones_like(layer.main.weight))
    layer.main.bias.assign(jt.zeros_like(layer.main.bias))
    layer.align_weights[0].assign(jt.ones_like(layer.align_weights[0]))
    layer.align_weights[1].assign(jt.ones_like(layer.align_weights[1]) * 2.0)
    layer.align_biases[0].assign(jt.zeros_like(layer.align_biases[0]))
    layer.align_biases[1].assign(jt.zeros_like(layer.align_biases[1]))
    x = jt.ones((1, 1, 3, 3))

    branch_zero = layer(x, branch=0).numpy()
    branch_one = layer(x, branch=1).numpy()

    np.testing.assert_allclose(branch_one, branch_zero * 2.0)


def test_target_csa_is_mean_of_pretraining_branches() -> None:
    jt.flags.use_cuda = 0
    layer = RepNRConv2d(2, 2, 3, padding=1, branch_num=3, use_aux=False)
    for index, value in enumerate([1.0, 2.0, 6.0]):
        layer.align_weights[index].assign(jt.ones_like(layer.align_weights[index]) * value)
        layer.align_biases[index].assign(jt.ones_like(layer.align_biases[index]) * value / 10.0)

    layer.generalize_target()

    np.testing.assert_allclose(layer.align_weights[-1].numpy(), 3.0)
    np.testing.assert_allclose(layer.align_biases[-1].numpy(), 0.3)


def test_fused_forward_matches_explicit_branches_with_nonzero_bias() -> None:
    jt.flags.use_cuda = 0
    layer = RepNRConv2d(3, 4, 3, padding=1, branch_num=2, use_aux=True)
    layer.align_weights[-1].assign(jt.rand_like(layer.align_weights[-1]) + 0.5)
    layer.align_biases[-1].assign(jt.rand_like(layer.align_biases[-1]) * 0.2 - 0.1)
    x = jt.rand((1, 3, 9, 11))

    explicit = layer(x, branch=-1, fused=False).numpy()
    reparameterized = layer(x, branch=-1, fused=True).numpy()

    assert np.max(np.abs(explicit - reparameterized)) < 1e-5


def test_repnr_unet_deploys_to_plain_unet() -> None:
    jt.flags.use_cuda = 0
    model = RepNRUNet(channels=2, branch_num=2, use_aux=True)
    for layer in model.repnr_layers:
        layer.align_weights[-1].assign(jt.rand_like(layer.align_weights[-1]) + 0.5)
        layer.align_biases[-1].assign(jt.zeros_like(layer.align_biases[-1]))
    x = jt.rand((1, 4, 32, 32))
    expected = model(x, branch=-1, fused=True).numpy()

    deployed = model.to_deploy(branch=-1)
    actual = deployed(x).numpy()

    assert deployed.__class__.__name__ == "UNet"
    assert np.max(np.abs(expected - actual)) < 1e-5


def test_finetune_stages_expose_only_the_expected_parameters() -> None:
    jt.flags.use_cuda = 0
    model = RepNRUNet(channels=2, branch_num=2, use_aux=True)
    alignment = model.set_alignment_stage()
    assert alignment
    assert all(not parameter.is_stop_grad() for parameter in alignment)
    assert all(layer.main.weight.is_stop_grad() for layer in model.repnr_layers)
    assert all(layer.aux.weight.is_stop_grad() for layer in model.repnr_layers)

    auxiliary = model.set_aux_stage()
    assert auxiliary
    assert all(not parameter.is_stop_grad() for parameter in auxiliary)
    assert all(layer.align_weights[-1].is_stop_grad() for layer in model.repnr_layers)
