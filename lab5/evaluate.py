"""Протоколы, расчёт метрик и сравнение распределений."""
import csv
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import get_dcf, get_eer
from exercises_blank import (CalibrationDataset, CalibrationLoss, LinearCalibrationModel,
                             s_norm, train_calibration)
from Optimizer import SGDOptimizer
from Scheduler import StepLRScheduler


def calibration_protocol(keys):
    rng = random.Random(42)
    groups = defaultdict(list)
    for path in keys:
        groups[path.split("/")[0]].append(path)
    speakers = sorted(groups)
    eligible = [s for s in speakers if len({p.split("/")[1] for p in groups[s]}) > 1]
    for _ in range(20000):
        paths = groups[rng.choice(eligible)]
        a, b = rng.sample(paths, 2)
        while a.split("/")[1] == b.split("/")[1]:
            a, b = rng.sample(paths, 2)
        yield f"1 {a} {b}"
    for _ in range(20000):
        a, b = rng.sample(speakers, 2)
        yield f"0 {rng.choice(groups[a])} {rng.choice(groups[b])}"


def cosine(features, lines):
    x = torch.nn.functional.normalize(torch.cat(list(features.values())), dim=1)
    ids = {key: i for i, key in enumerate(features)}
    pairs = [(ids[a], ids[b]) for _, a, b in map(str.split, lines)]
    left, right = zip(*pairs)
    return (x[list(left)] * x[list(right)]).sum(1).numpy()


def evaluate(protocol, clean, noisy, calib, cohort, out):
    if {k.split("/")[0] for k in clean} & {k.split("/")[0] for k in cohort}:
        raise ValueError("Test and cohort speakers overlap")
    target = np.array([line.startswith("1 ") for line in protocol])
    raw = cosine(clean, protocol)
    mp3 = cosine(noisy, protocol)
    # Отдельно проверяем значение eps из шаблона и формулу без завышения sigma.
    norm = np.array(s_norm(noisy, protocol, cohort, N_s=100, eps=1e-6)[0])
    template = np.array(s_norm(noisy, protocol, cohort, N_s=100, eps=.6)[0])
    training = list(calibration_protocol(calib))
    (out / "calibration.txt").write_text("\n".join(training))
    scores = cosine(calib, training)
    loader = torch.utils.data.DataLoader(CalibrationDataset(scores[:20000], scores[20000:]))
    model = LinearCalibrationModel()
    optim = SGDOptimizer(model.parameters(), lr=5, weight_decay=0)
    scheduler = StepLRScheduler(optim, test_interval=100, lr_decay=.1)
    train_calibration(loader, model, CalibrationLoss(.5), optim, scheduler, 300)
    torch.save(model.state_dict(), out / "calibration.pt")
    a, b = model.calib_params.weight.item(), model.calib_params.bias.item()
    print("LLR =", a, "* score +", b)
    calibrated = a * raw + b
    tests = [("Оригинал", raw), ("MP3", mp3), ("MP3 + S-норма", norm),
             ("MP3 + S-норма (ε = 0,6)", template), ("После калибровки", calibrated)]
    np.savez_compressed(out / "scores.npz", trials=protocol, target=target, raw=raw,
                        mp3=mp3, norm=norm, template=template, calibrated=calibrated)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Условие", "EER (%)", "T_EER", "minDCF", "T_min", "actDCF", "T_act"])
        for ax, (title, values) in zip(axes.flat, tests):
            pos, neg = values[target], values[~target]
            eer, threshold = get_eer(pos, neg)
            row = [title, eer, threshold, *get_dcf(pos, neg, P_target=.5)]
            print(*row)
            writer.writerow(row)
            bins = np.linspace(values.min(), values.max(), 90)
            for x, label, color in [(neg, "Разные дикторы", "#31689b"), (pos, "Один диктор", "#cc592c")]:
                ax.hist(x, bins=bins, color=color, density=True, alpha=.7, label=label)
            ax.axvline(threshold, color="black", ls="--", label="Порог EER")
            ax.set(title=f"{title} · EER {eer:.2f}%", xlabel="Оценка", ylabel="Плотность")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.savefig(out / "histograms.png", dpi=150)
    plt.close(fig)
