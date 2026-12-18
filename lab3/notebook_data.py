"""Data preparation and forward-only checks for lab3_blank.ipynb."""

import hashlib
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import torch

import constants as cfg


def download(url, target, digest=None):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name}", flush=True)
    offset = part.stat().st_size if digest and part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Invalid download range for {target}")
        else:
            offset = 0
        remaining = int(response.headers.get("Content-Length", 0))
        with part.open("ab" if offset else "wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                if stream.tell() // 268435456 > (stream.tell() - len(chunk)) // 268435456:
                    print(f"{target.name}: {stream.tell() / 2**30:.2f} GiB", flush=True)
        if remaining and part.stat().st_size != offset + remaining:
            raise OSError(f"Incomplete download: {part}")
    if digest:
        with part.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != digest:
                raise ValueError(f"MD5 mismatch: {part}")
    elif not part.read_bytes().startswith((b"1 id", b"2 id", b"3 id")):
        raise ValueError(f"Invalid VoxCeleb protocol: {part}")
    part.replace(target)


def protocol_lists(root):
    speakers = sorted(p.name for p in root.glob("id*") if p.is_dir())
    files = {p.relative_to(root).as_posix() for p in root.glob("id*/*/*.wav")}
    print(f"{root}: {len(speakers)} speakers, {len(files)} WAV")
    if len(speakers) != 1211 or len(files) != 148642:
        raise ValueError("Incomplete VoxCeleb1 Dev")
    excluded = {p.name for p in cfg.DEFAULT_VOXCELEB_TEST_DIR.glob("id*") if p.is_dir()}
    if len(excluded) != 40 or excluded.intersection(speakers):
        raise ValueError("Check VoxCeleb1 Test speakers")
    protocol = cfg.IDENTIFICATION_PROTOCOL_PATH
    if not protocol.exists():
        url = next(u for u in cfg.PROTOCOL_LIST_PATH.read_text().splitlines()
                   if u.endswith("/iden_split.txt"))
        download(url, protocol)
    splits = {"1": [], "2": [], "3": []}
    for line in protocol.read_text(encoding="utf-8").splitlines():
        split, path = line.split()
        speaker = path.split("/")[0]
        if speaker not in excluded:
            files.remove(path)
            splits[split].append(f"{speaker} {path}")
    if files or any({row.split()[0] for row in rows} != set(speakers)
                    for rows in splits.values()):
        raise ValueError("Check iden_split.txt against VoxCeleb1 Dev")
    return list(splits.values())


def prepare_augmentation(archive_dir=None):
    from scipy.io import wavfile

    for line in cfg.AUGMENTATION_DATASET_LIST_PATH.read_text().splitlines():
        url, digest = line.split()
        archive = cfg.DATA_DIR / url.split("/")[-1]
        musan = archive == cfg.MUSAN_ARCHIVE_PATH
        destination = cfg.MUSAN_PATH if musan else cfg.RIR_PATH
        marker = cfg.DATA_DIR / (archive.name + ".preparing")
        if not marker.exists() and next(destination.rglob("*.wav"), None):
            continue
        if archive_dir is not None and (archive_dir / archive.name).is_file():
            archive = archive_dir / archive.name
        if archive.is_file():
            print(f"Checking {archive}", flush=True)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() != digest:
                    raise ValueError(f"MD5 mismatch: {archive}")
        else:
            download(url.replace("http://", "https://"), archive, digest)
        marker.touch()
        print(f"MD5 OK. Extracting {archive.name}", flush=True)
        targets = [] if musan else list(cfg.RIR_EXTRACTION_TARGETS)
        subprocess.run(["tar.exe", "-xf", str(archive), "-C", str(cfg.DATA_DIR), *targets],
                       check=True)
        if musan:
            source = cfg.DATA_DIR / "musan"
            for index, path in enumerate(source.glob("*/*/*.wav")):
                if index % 500 == 0:
                    print(f"MUSAN files processed: {index}", flush=True)
                rate, audio = wavfile.read(path)
                folder = destination / path.relative_to(source).with_suffix("")
                folder.mkdir(parents=True, exist_ok=True)
                for start in range(0, len(audio) - 5 * rate, 3 * rate):
                    wavfile.write(folder / f"{start // rate:05d}.wav", rate,
                                  audio[start:start + 5 * rate])
        marker.unlink()


def augmentation_paths(archive_dir=None):
    prepare_augmentation(archive_dir)
    for path in (cfg.MUSAN_PATH / "noise", cfg.MUSAN_PATH / "speech",
                 cfg.MUSAN_PATH / "music", cfg.RIR_PATH):
        if not next(path.rglob("*.wav"), None):
            raise FileNotFoundError(f"No WAV files in {path}")
    return cfg.MUSAN_PATH, cfg.RIR_PATH


@torch.inference_mode()
def check_batch(model, loader):
    model.eval()
    audio, labels = next(iter(loader))
    embeddings = model(audio)
    loss, _ = model(audio, labels)
    if not torch.isfinite(embeddings).all() or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite forward pass")
    print(f"{embeddings.device}: {tuple(audio.shape)} -> {tuple(embeddings.shape)}, finite")
