"""Load the speaker encoder from a full Lab 3 checkpoint."""

import torch

from . import constants
from .exercises_blank import ResNet
from .ResNetBlocks import BasicBlock


def load_encoder(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    prefix = "speaker_model."
    weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    model = ResNet(
        BasicBlock,
        layers=constants.RESNET_LAYERS,
        activation=torch.nn.ReLU,
        num_filters=constants.RESNET_FILTERS,
        nOut=constants.EMBEDDING_SIZE,
        encoder_type=constants.ENCODER_STATISTICAL_POOLING,
        n_mels=constants.MEL_FILTERS,
        log_input=True,
    )
    model.load_state_dict(weights)
    return model.to(device).eval()
