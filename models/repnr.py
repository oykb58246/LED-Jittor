"""Camera-specific alignment and OMNR branches for Jittor LED.

Terminology follows the paper and official code:
- CSA: per-camera, channel-wise scale and bias before a shared convolution.
- OMNR/aux: a parallel target-camera convolution, zero initialized.
- RepNR: the training structure that can fuse into one convolution.
"""

from typing import List, Optional, Tuple

import jittor as jt
from jittor import init, nn

from models.unet import UNet


class RepNRConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        branch_num: int = 5,
        use_aux: bool = True,
        bias: bool = True,
    ) -> None:
        if branch_num < 1:
            raise ValueError("branch_num must be at least one")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.branch_num = branch_num
        self.use_aux = use_aux

        self.main = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.align_weights = nn.ParameterList(
            [jt.ones((1, in_channels, 1, 1)) for _ in range(branch_num + 1)]
        )
        self.align_biases = nn.ParameterList(
            [jt.zeros((1, in_channels, 1, 1)) for _ in range(branch_num + 1)]
        )

        if use_aux:
            self.aux = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
            )
            init.zero_(self.aux.weight)
            init.zero_(self.aux.bias)
        else:
            self.aux = None

        self.cur_branch = -1
        self.fused_forward = False

    def _resolve_branch(self, branch: Optional[int]) -> int:
        index = self.cur_branch if branch is None else branch
        if index == -1:
            return self.branch_num
        if not 0 <= index < self.branch_num:
            raise IndexError(f"CSA branch must be -1 or 0..{self.branch_num - 1}, got {index}")
        return index

    def fused_weight_bias(self, branch: Optional[int] = None) -> Tuple[jt.Var, jt.Var]:
        index = self._resolve_branch(branch)
        scale = self.align_weights[index]
        shift = self.align_biases[index]
        weight = self.main.weight * scale
        shift_bias = (self.main.weight * shift).sum(3).sum(2).sum(1)
        if self.main.bias is None:
            bias = shift_bias
        else:
            bias = self.main.bias + shift_bias
        if self.aux is not None:
            weight = weight + self.aux.weight
            bias = bias + self.aux.bias
        return weight, bias

    def execute(
        self,
        x: jt.Var,
        branch: Optional[int] = None,
        fused: Optional[bool] = None,
    ) -> jt.Var:
        index = self._resolve_branch(branch)
        use_fused = self.fused_forward if fused is None else fused
        if use_fused:
            weight, bias = self.fused_weight_bias(branch)
            return nn.conv2d(x, weight, bias, stride=self.stride, padding=self.padding)

        if self.padding:
            padding = self.padding if isinstance(self.padding, tuple) else (self.padding, self.padding)
            padded = nn.pad(
                x,
                (padding[1], padding[1], padding[0], padding[0]),
                mode="constant",
                value=0.0,
            )
            aligned = padded * self.align_weights[index] + self.align_biases[index]
            output = nn.conv2d(
                aligned,
                self.main.weight,
                self.main.bias,
                stride=self.stride,
                padding=0,
            )
        else:
            aligned = x * self.align_weights[index] + self.align_biases[index]
            output = self.main(aligned)
        if self.aux is not None:
            output = output + self.aux(x)
        return output

    def generalize_target(self) -> None:
        average_weight = self.align_weights[0]
        average_bias = self.align_biases[0]
        for index in range(1, self.branch_num):
            average_weight = average_weight + self.align_weights[index]
            average_bias = average_bias + self.align_biases[index]
        self.align_weights[-1].assign(average_weight / self.branch_num)
        self.align_biases[-1].assign(average_bias / self.branch_num)

    def _stop_all_gradients(self) -> None:
        for parameter in self.parameters():
            parameter.stop_grad()

    def pretrain_parameters(self) -> List[jt.Var]:
        self._stop_all_gradients()
        selected = list(self.main.parameters())
        for index in range(self.branch_num):
            selected.extend([self.align_weights[index], self.align_biases[index]])
        for parameter in selected:
            parameter.start_grad()
        return selected

    def target_alignment_parameters(self) -> List[jt.Var]:
        self._stop_all_gradients()
        selected = [self.align_weights[-1], self.align_biases[-1]]
        for parameter in selected:
            parameter.start_grad()
        return selected

    def aux_parameters(self) -> List[jt.Var]:
        self._stop_all_gradients()
        if self.aux is None:
            return []
        selected = list(self.aux.parameters())
        for parameter in selected:
            parameter.start_grad()
        return selected


class RepNRUNet(UNet):
    """Official U-Net with every 3x3 Conv2d replaced except conv10_1."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        channels: int = 32,
        *,
        branch_num: int = 5,
        use_aux: bool = True,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.branch_num = branch_num
        self.use_aux = use_aux
        self._repnr_layers: List[RepNRConv2d] = []

        def factory(in_ch, out_ch, kernel_size, stride=1, padding=0, bias=True):
            layer = RepNRConv2d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=padding,
                branch_num=branch_num,
                use_aux=use_aux,
                bias=bias,
            )
            self._repnr_layers.append(layer)
            return layer

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            conv_factory=factory,
        )

    @property
    def repnr_layers(self) -> Tuple[RepNRConv2d, ...]:
        return tuple(self._repnr_layers)

    def execute(self, x: jt.Var, branch: int = -1, fused: bool = False) -> jt.Var:
        for layer in self._repnr_layers:
            layer.cur_branch = branch
            layer.fused_forward = fused
        return super().execute(x)

    def generalize_target(self) -> None:
        for layer in self._repnr_layers:
            layer.generalize_target()

    def set_pretrain_stage(self) -> List[jt.Var]:
        parameters: List[jt.Var] = []
        for layer in self._repnr_layers:
            parameters.extend(layer.pretrain_parameters())
        for parameter in self.conv10_1.parameters():
            parameter.start_grad()
            parameters.append(parameter)
        for upsample in (self.upv6, self.upv7, self.upv8, self.upv9):
            for parameter in upsample.parameters():
                parameter.start_grad()
                parameters.append(parameter)
        return parameters

    def set_alignment_stage(self) -> List[jt.Var]:
        for parameter in self.parameters():
            parameter.stop_grad()
        parameters: List[jt.Var] = []
        for layer in self._repnr_layers:
            parameters.extend(layer.target_alignment_parameters())
        return parameters

    def set_aux_stage(self) -> List[jt.Var]:
        for parameter in self.parameters():
            parameter.stop_grad()
        parameters: List[jt.Var] = []
        for layer in self._repnr_layers:
            parameters.extend(layer.aux_parameters())
        return parameters

    def to_deploy(self, branch: int = -1) -> UNet:
        """Fuse CSA and OMNR into an ordinary U-Net for inference."""
        deployed = UNet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            channels=self.channels,
        )
        for name, layer in self.__dict__.items():
            if not isinstance(layer, RepNRConv2d):
                continue
            target = getattr(deployed, name)
            weight, bias = layer.fused_weight_bias(branch)
            target.weight.assign(weight)
            if target.bias is not None:
                target.bias.assign(bias)

        for name in ("upv6", "upv7", "upv8", "upv9", "conv10_1"):
            source = getattr(self, name)
            target = getattr(deployed, name)
            target.weight.assign(source.weight)
            if target.bias is not None and source.bias is not None:
                target.bias.assign(source.bias)
        return deployed
