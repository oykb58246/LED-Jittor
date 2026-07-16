import numpy as np
import jittor as jt

from models.unet import UNet


def test_unet_preserves_odd_input_shape() -> None:
    jt.flags.use_cuda = 0
    model = UNet(in_channels=4, out_channels=4, channels=4)
    output = model(jt.rand((1, 4, 33, 35)))
    output.sync()
    assert tuple(output.shape) == (1, 4, 33, 35)


def test_unet_supports_one_optimizer_step() -> None:
    jt.flags.use_cuda = 0
    model = UNet(in_channels=4, out_channels=4, channels=4)
    optimizer = jt.optim.Adam(model.parameters(), lr=1e-3)
    before = model.conv1_1.weight.numpy().copy()
    prediction = model(jt.rand((1, 4, 32, 32)))
    loss = jt.abs(prediction).mean()
    optimizer.step(loss)
    jt.sync_all()
    assert not np.array_equal(before, model.conv1_1.weight.numpy())
