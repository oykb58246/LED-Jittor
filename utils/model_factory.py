"""Build and call the three models used by the E0/E1/E2 experiments."""

from typing import Dict, List, Tuple

import jittor as jt

from models.repnr import RepNRUNet
from models.unet import UNet


MODEL_ALIASES = {
    "baseline": "unet",
    "unet": "unet",
    "csa": "csa",
    "repnr": "repnr",
}


def build_model(config: Dict) -> Tuple[object, str]:
    raw_kind = str(config.get("kind", "repnr")).lower()
    if raw_kind not in MODEL_ALIASES:
        raise ValueError(f"Unknown model kind '{raw_kind}', choose unet/csa/repnr")
    kind = MODEL_ALIASES[raw_kind]
    common = {
        "in_channels": int(config.get("in_channels", 4)),
        "out_channels": int(config.get("out_channels", 4)),
        "channels": int(config.get("channels", 32)),
    }
    if kind == "unet":
        return UNet(**common), kind
    return (
        RepNRUNet(
            **common,
            branch_num=int(config.get("branch_num", 5)),
            use_aux=kind == "repnr",
        ),
        kind,
    )


def forward_model(model, kind: str, x: jt.Var, *, branch: int = -1, fused: bool = False) -> jt.Var:
    if kind == "unet":
        return model(x)
    return model(x, branch=branch, fused=fused)


def pretrain_parameters(model, kind: str) -> List[jt.Var]:
    if kind == "unet":
        parameters = list(model.parameters())
        for parameter in parameters:
            parameter.start_grad()
        return parameters
    return model.set_pretrain_stage()


def alignment_parameters(model, kind: str) -> List[jt.Var]:
    if kind == "unet":
        parameters = list(model.parameters())
        for parameter in parameters:
            parameter.start_grad()
        return parameters
    return model.set_alignment_stage()


def auxiliary_parameters(model, kind: str) -> List[jt.Var]:
    if kind != "repnr":
        return []
    return model.set_aux_stage()
