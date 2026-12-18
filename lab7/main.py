"""Эксперименты по диаризации на синтетических записях VoxCeleb1."""
import csv
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering

from ResNetSE34V2 import MainModel
from scorelib.metrics import der
from scorelib.turn import Turn
from scorelib.rttm import write_rttm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.baseline import DATA, baseline
from lab3.encoder import load_encoder
from lab3.constants import latest_checkpoint, DEFAULT_AUGMENTED_CHECKPOINT_DIR

OUT = HERE / "results"
SR = 16000


def turn(start, end, label, n):
    return Turn(float(start), offset=float(end), speaker_id=f"speaker_{label}", file_id=f"synth{n}")


def synthesize(n):
    rng = random.Random(42)
    root = DATA / "voxceleb1_test/wav"
    speakers = rng.sample(sorted(root.glob("id*")), n)
    files = [sorted(p.glob("*/*.wav")) for p in speakers]
    chunks, ref = [], []
    for i in range(3 * n):
        label = i % n
        audio, rate = sf.read(rng.choice(files[label]), dtype="float32")
        assert rate == SR and audio.ndim == 1
        length = 3 * SR
        start = rng.randint(0, len(audio) - length) if len(audio) >= length else 0
        chunks.extend([np.resize(audio[start:], length), np.zeros(SR // 5, np.float32)])
        ref.append(turn(i * 3.2, i * 3.2 + 3, label, n))
    wave = np.concatenate(chunks)
    sf.write(OUT / f"synth{n}.wav", wave, SR)
    write_rttm(str(OUT / f"synth{n}_ref.rttm"), ref)
    return torch.from_numpy(wave), ref


def segments(labels, window, step, n):
    # При смене метки граница проходит посередине между центрами окон.
    edges = [0] + (np.flatnonzero(np.diff(labels)) + 1).tolist() + [len(labels)]
    times = [0.] + [(i - .5) * step + window / 2 for i in edges[1:-1]]
    times.append((len(labels) - 1) * step + window)
    return [turn(a, b, labels[i], n) for i, a, b in zip(edges, times, times[1:])]


def experiments():
    for n, win, step in [(3, 2, .5), (3, 1, .5), (3, 3, .5), (3, 2, .25),
                         (3, 2, 1), (2, 2, .5), (5, 2, .5)]:
        yield n, win, step, "agglo", AgglomerativeClustering(n, metric="cosine", linkage="average")
    yield 3, 2, .5, "kmeans", KMeans(3, random_state=0)
    yield 3, 2, .5, "spectral", SpectralClustering(3, affinity="nearest_neighbors", random_state=0)
    for eps, k in [(.6, 5), (.4, 5), (.6, 3)]:
        yield 3, 2, .5, f"dbscan_{eps}_{k}", DBSCAN(eps=eps, min_samples=k, metric="cosine")


def update_comparison(checkpoint, baseline_der, lab3_der):
    report = OUT / "analysis.md"
    if not report.exists():
        return
    lines = report.read_text(encoding="utf-8").splitlines()
    values = f"{baseline_der:.2f} / {lab3_der:.2f}".replace(".", ",")
    delta = f"{lab3_der - baseline_der:+.2f}".replace(".", ",")
    for i, line in enumerate(lines):
        if line.startswith("| Экстрактор |"):
            lines[i] = f"| Экстрактор | штатный / № 3, `{checkpoint.name}` | {values} |"
        elif line.startswith("4. Замена модели"):
            lines[i] = (f"4. Замена модели на `{checkpoint.name}` дала изменение DER на {delta} п. п. "
                        "Одной короткой записи недостаточно для общего вывода о превосходстве модели.")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    checkpoint = latest_checkpoint()
    if checkpoint is None:
        raise FileNotFoundError(f"No Lab 3 checkpoints in {DEFAULT_AUGMENTED_CHECKPOINT_DIR}")
    print("Lab 3:", checkpoint, flush=True)
    lab3_name = "lab3_aug_" + checkpoint.stem.split("_")[-1]
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recordings = {n: synthesize(n) for n in (3, 2, 5)}
    with (OUT / "der.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "speakers", "window", "step", "algorithm", "clusters", "noise", "DER_percent"])
        comparison = {}
        for name in ("baseline", lab3_name):
            model = (baseline(MainModel, device) if name == "baseline" else
                     load_encoder(checkpoint, device))
            cache = {}
            for n, win, step, algo, cluster in experiments():
                wave, ref = recordings[n]
                key = n, win, step
                if key not in cache:
                    frames = wave.unfold(0, int(win * SR), int(step * SR))
                    cache[key] = torch.cat([model(x.contiguous().to(device)) for x in frames.split(64)]).cpu().numpy()
                labels = cluster.fit_predict(cache[key])
                hyp = segments(labels, win, step, n)
                write_rttm(str(OUT / f"{name}_{n}_{win}_{step}_{algo}.rttm"), hyp)
                _, error = der(ref, hyp)
                if (n, win, step, algo) == (3, 2, .5, "agglo"):
                    comparison[name] = error
                row = [name, n, win, step, algo, len(set(labels) - {-1}), sum(labels == -1), error]
                print(*row, flush=True)
                writer.writerow(row)
                f.flush()
                if name != "baseline":
                    break
    update_comparison(checkpoint, comparison["baseline"], comparison[lab3_name])


if __name__ == "__main__":
    main()
