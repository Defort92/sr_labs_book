"""Shared loader for the course ResNetSE34V2 checkpoint."""
from pathlib import Path
import torch

DATA = Path(__file__).resolve().parents[1] / "data"


def baseline(factory, device):
    path = DATA / "models/baseline_v2_ap.model"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = factory(nOut=512, encoder_type="ASP", n_mels=64, log_input=True)
    model.load_state_dict({k.split("__S__.", 1)[1]: v for k, v in state.items()
                           if "__S__." in k})
    return model.eval().to(device)
