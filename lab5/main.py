"""Адаптация и калибровка. Запуск из корня проекта через python lab5/main.py."""
import argparse
import sys
import zipfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.baseline import DATA, baseline
from ResNetSE34V2 import MainModel
from features import extract

OUT = HERE / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vox1-only", action="store_true", help="Подготовить только VoxCeleb1")
    parser.add_argument("--vox2", type=Path, help="Архив ZIP или распакованная папка aac")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = baseline(MainModel, "cuda" if torch.cuda.is_available() else "cpu")
    root = DATA / "voxceleb1_test"
    protocol = (root / "veri_test2.txt").read_text().splitlines()
    paths = sorted({p for line in protocol for p in line.split()[1:]})
    clean, noisy = extract(model, root / "wav", paths, 500, "vox1")
    if args.vox1_only:
        return
    source = args.vox2 or DATA / "vox2_test_aac.zip"
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            paths = sorted(p for p in archive.namelist() if p.endswith(".m4a") and not p.startswith("__MACOSX/"))
    else:
        source = args.vox2 or DATA / "voxceleb2_test/aac"
        paths = sorted(p.relative_to(source).as_posix() for p in source.rglob("*.m4a"))
    print("VoxCeleb2 files:", len(paths), flush=True)
    if not paths:
        raise FileNotFoundError(source)
    calib, cohort = extract(model, source, paths, 1000, "vox2")
    from evaluate import evaluate
    evaluate(protocol, clean, noisy, calib, cohort, OUT)


if __name__ == "__main__":
    main()
