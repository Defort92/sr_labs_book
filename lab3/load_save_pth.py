# Load and save pth files


# Import of modules
import os
from pathlib import Path

import torch

from constants import CHECKPOINT_FILENAME_TEMPLATE, latest_checkpoint


def saveParameters(model, optimizer, scheduler, num_epoch, path):
    # Save parameters
    
    checkpoint = {}
    checkpoint['model']     = model.state_dict()
    checkpoint['optimizer'] = optimizer.state_dict()
    checkpoint['scheduler'] = scheduler[0].state_dict()
    checkpoint['num_epoch'] = num_epoch
    
    if not os.path.exists(path):
        os.makedirs(path)
    
    filename = CHECKPOINT_FILENAME_TEMPLATE.format(epoch=num_epoch)
    target = Path(path) / filename
    temporary = target.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(target)


def resume_training(model, optimizer, scheduler, directory, steps_per_epoch, max_epoch):
    path = latest_checkpoint(directory)
    if path is None:
        print(f"No checkpoint in {directory}. Starting epoch 1/{max_epoch}.", flush=True)
        return 0
    completed = loadParameters(model, optimizer, scheduler, path) + 1
    if path.name != CHECKPOINT_FILENAME_TEMPLATE.format(epoch=completed - 1):
        raise ValueError(f"Checkpoint epoch mismatch: {path}, completed={completed}")
    schedule = scheduler[0]
    if (schedule.total_steps != max_epoch * steps_per_epoch
            or schedule.last_epoch != completed * steps_per_epoch):
        raise ValueError(f"OneCycleLR step count does not match training settings: {path}")
    print(f"Loaded {path.name}, completed {completed}/{max_epoch}.", flush=True)
    if completed < max_epoch:
        print(f"Resuming epoch {completed + 1}/{max_epoch}.", flush=True)
    return completed
    
def loadParameters(model, optimizer, scheduler, path):
    # Load parameters

    device = next(model.parameters()).device
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    
    model.load_state_dict(checkpoint['model'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None:
        scheduler[0].load_state_dict(checkpoint['scheduler'])
    
    return checkpoint['num_epoch']
