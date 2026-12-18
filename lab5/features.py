"""Подготовка аудио в памяти и извлечение эмбеддингов парами (WAV, MP3)."""
import io
import zipfile
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from common.baseline import DATA


def decode(source):
    with av.open(source) as stream:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = [out.to_ndarray() for frame in stream.decode(audio=0)
                  for out in resampler.resample(frame)]
        chunks.extend(out.to_ndarray() for out in resampler.resample(None))
        return np.concatenate(chunks, axis=1)[0]


def mp3(audio):
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=16000)
        stream.layout = "mono"
        stream.bit_rate = 16000
        frame = av.AudioFrame.from_ndarray(audio[None], format="s16", layout="mono")
        frame.sample_rate = 16000
        for packet in stream.encode(frame) + stream.encode(None):
            out.mux(packet)
    buffer.seek(0)
    return decode(buffer)


class Recordings(Dataset):
    def __init__(self, source, paths, frames):
        self.source = Path(source)
        self.paths = paths
        self.length = frames * 160 + 240
        self.archive = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        if self.source.suffix == ".zip":
            if self.archive is None:
                self.archive = zipfile.ZipFile(self.source)
            audio = decode(io.BytesIO(self.archive.read(path)))
        elif path.endswith(".wav"):
            audio, sr = sf.read(self.source / path, dtype="int16")
            assert sr == 16000 and audio.ndim == 1
        else:
            audio = decode(str(self.source / path))
        # Один фрагмент с начала записи, короткие записи повторяем как в loadWAV.
        if not len(audio):
            raise ValueError(path)
        pair = np.stack([np.resize(x, self.length) for x in (audio, mp3(audio))])
        return pair.astype(np.float32) / 32768


@torch.inference_mode()
def extract(model, source, paths, frames, name):
    cache = DATA / f"lab5_{name}.pt"
    keys = ["/".join(Path(p).with_suffix(".wav").parts[-3:]) for p in paths]
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["keys"] == keys:
            return saved["features"]
    loader = DataLoader(Recordings(source, paths, frames), batch_size=16, num_workers=4)
    batches = []
    device = next(model.parameters()).device
    for i, batch in enumerate(loader):
        x = model(batch.flatten(0, 1).to(device))
        batches.append(x.reshape(len(batch), 2, -1).cpu())
        if i % 50 == 0:
            print(name, i, "/", len(loader), flush=True)
    matrix = torch.cat(batches)
    features = [dict(zip(keys, side.split(1))) for side in matrix.unbind(1)]
    temporary = cache.with_suffix(".tmp")
    torch.save({"keys": keys, "features": features}, temporary)
    temporary.replace(cache)
    return features
