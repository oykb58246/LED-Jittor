"""Jittor port of the official LED/SID U-Net backbone."""

from typing import Callable, Optional

import jittor as jt
from jittor import nn


ConvFactory = Callable[..., nn.Module]


class UNet(nn.Module):
    """Four-level U-Net used by Learning to See in the Dark and LED."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        channels: int = 32,
        *,
        conv_factory: Optional[ConvFactory] = None,
    ) -> None:
        conv = conv_factory or nn.Conv2d

        self.conv1_1 = conv(in_channels, channels, 3, stride=1, padding=1)
        self.conv1_2 = conv(channels, channels, 3, stride=1, padding=1)
        self.pool1 = nn.Pool(2, stride=2, op="maximum")

        self.conv2_1 = conv(channels, channels * 2, 3, stride=1, padding=1)
        self.conv2_2 = conv(channels * 2, channels * 2, 3, stride=1, padding=1)
        self.pool2 = nn.Pool(2, stride=2, op="maximum")

        self.conv3_1 = conv(channels * 2, channels * 4, 3, stride=1, padding=1)
        self.conv3_2 = conv(channels * 4, channels * 4, 3, stride=1, padding=1)
        self.pool3 = nn.Pool(2, stride=2, op="maximum")

        self.conv4_1 = conv(channels * 4, channels * 8, 3, stride=1, padding=1)
        self.conv4_2 = conv(channels * 8, channels * 8, 3, stride=1, padding=1)
        self.pool4 = nn.Pool(2, stride=2, op="maximum")

        self.conv5_1 = conv(channels * 8, channels * 16, 3, stride=1, padding=1)
        self.conv5_2 = conv(channels * 16, channels * 16, 3, stride=1, padding=1)

        self.upv6 = nn.ConvTranspose(channels * 16, channels * 8, 2, stride=2)
        self.conv6_1 = conv(channels * 16, channels * 8, 3, stride=1, padding=1)
        self.conv6_2 = conv(channels * 8, channels * 8, 3, stride=1, padding=1)

        self.upv7 = nn.ConvTranspose(channels * 8, channels * 4, 2, stride=2)
        self.conv7_1 = conv(channels * 8, channels * 4, 3, stride=1, padding=1)
        self.conv7_2 = conv(channels * 4, channels * 4, 3, stride=1, padding=1)

        self.upv8 = nn.ConvTranspose(channels * 4, channels * 2, 2, stride=2)
        self.conv8_1 = conv(channels * 4, channels * 2, 3, stride=1, padding=1)
        self.conv8_2 = conv(channels * 2, channels * 2, 3, stride=1, padding=1)

        self.upv9 = nn.ConvTranspose(channels * 2, channels, 2, stride=2)
        self.conv9_1 = conv(channels * 2, channels, 3, stride=1, padding=1)
        self.conv9_2 = conv(channels, channels, 3, stride=1, padding=1)

        # The official RepNR conversion explicitly leaves this output layer unchanged.
        self.conv10_1 = nn.Conv2d(channels, out_channels, 1, stride=1)

    @staticmethod
    def _lrelu(x: jt.Var) -> jt.Var:
        return jt.maximum(0.2 * x, x)

    @staticmethod
    def _pad_to_factor(x: jt.Var, factor: int = 16):
        _, _, height, width = x.shape
        delta_height = (-height) % factor
        delta_width = (-width) % factor
        top = delta_height // 2
        bottom = delta_height - top
        left = delta_width // 2
        right = delta_width - left
        if delta_height or delta_width:
            x = nn.pad(x, (left, right, top, bottom), mode="reflect")
        crop = (left, left + width, top, top + height)
        return x, crop

    def execute(self, x: jt.Var) -> jt.Var:
        x, (left, right, top, bottom) = self._pad_to_factor(x)

        conv1 = self._lrelu(self.conv1_1(x))
        conv1 = self._lrelu(self.conv1_2(conv1))
        pool1 = self.pool1(conv1)

        conv2 = self._lrelu(self.conv2_1(pool1))
        conv2 = self._lrelu(self.conv2_2(conv2))
        pool2 = self.pool2(conv2)

        conv3 = self._lrelu(self.conv3_1(pool2))
        conv3 = self._lrelu(self.conv3_2(conv3))
        pool3 = self.pool3(conv3)

        conv4 = self._lrelu(self.conv4_1(pool3))
        conv4 = self._lrelu(self.conv4_2(conv4))
        pool4 = self.pool4(conv4)

        conv5 = self._lrelu(self.conv5_1(pool4))
        conv5 = self._lrelu(self.conv5_2(conv5))

        up6 = jt.concat([self.upv6(conv5), conv4], dim=1)
        conv6 = self._lrelu(self.conv6_1(up6))
        conv6 = self._lrelu(self.conv6_2(conv6))

        up7 = jt.concat([self.upv7(conv6), conv3], dim=1)
        conv7 = self._lrelu(self.conv7_1(up7))
        conv7 = self._lrelu(self.conv7_2(conv7))

        up8 = jt.concat([self.upv8(conv7), conv2], dim=1)
        conv8 = self._lrelu(self.conv8_1(up8))
        conv8 = self._lrelu(self.conv8_2(conv8))

        up9 = jt.concat([self.upv9(conv8), conv1], dim=1)
        conv9 = self._lrelu(self.conv9_1(up9))
        conv9 = self._lrelu(self.conv9_2(conv9))

        output = self.conv10_1(conv9)
        return output[:, :, top:bottom, left:right]
