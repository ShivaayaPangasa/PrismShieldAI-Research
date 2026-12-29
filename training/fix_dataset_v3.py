"""
PrismShieldAI dataset repair (v3). Run this ONLY in your copy of the project.

Why: build_research_dataset_v2.py named each audio clip after the video's file
name (for example 00028_clip0.wav). FakeAVCeleb reuses those names across
people, so later videos overwrote earlier clips.

What this does
  1. Backs up the CSV, weights and results (first run only).
  2. Re-extracts every clip listed in the CSV under a unique name.
     Face crops are reused, so face extraction is NOT run again.
  3. identity split: no person appears in two splits. This counts the person in
     the folder AND every id in the file name (fake videos name a second person).
     Videos that mix people from different splits are dropped. The training
     videos are then balanced as before (all real + 2x fake).
     video split: keeps the old split, only the audio is corrected.
  4. Writes processed_dataset/research_dataset.csv.

Run from the project root:
    python training/fix_dataset_v3.py --dry-run          (counts only, writes nothing)
    python training/fix_dataset_v3.py                    (identity split: main result)
    python training/fix_dataset_v3.py --split video      (old split: optional comparison)
"""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "processed_dataset" / "research_dataset.csv"
BACKUP_CSV = ROOT / "processed_dataset" / "research_dataset_buggy_backup.csv"
SEED = 42
CLIP_SECONDS = 5.0
SAMPLE_RATE = 16000


def stop_if_original_repo():
    config = ROOT / ".git" / "config"
    original = r"ShivaayaPangasa/PrismShieldAI(\.git)?/?\s*$"
    if config.exists() and re.search(original, config.read_text(errors="ignore"), re.I | re.M):
        raise SystemExit("STOPPED: this folder is still linked to your ORIGINAL GitHub repo.\n"
                         "Run this only in your copy, after deleting the copy's .git folder.")


def posix(path_text):
    return str(path_text).replace("\\", "/")


def people_in(source_video):
    parts = posix(source_video).split("/")
    return set(re.findall(r"id\d{5}", parts[-1])) | {parts[-2]}


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    utils = ROOT / "audio" / "audio_utils.py"  # your machine's path is written here
    if utils.exists():
        match = re.search(r'FFMPEG_PATH\s*=\s*Path\(\s*r?"([^"]+)"', utils.read_text(errors="ignore"))
        if match and Path(match.group(1)).exists():
            return match.group(1)
    return None


def ready_check(df, dataset, ffmpeg):
    faces = sum((ROOT / posix(p)).exists() for p in df["image_path"])
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = False
    checks = [
        ("FakeAVCeleb videos", dataset.exists()),
        ("datasets/fusion_dataset.py", (ROOT / "datasets" / "fusion_dataset.py").exists()),
        (f"face crops ({faces} of {len(df)})", faces == len(df)),
        ("ffmpeg", ffmpeg is not None),
    ]
    print("\nReady check")
    for name, ok in checks:
        print(f"  {'OK     ' if ok else 'MISSING'}  {name}")
    print(f"  {'OK     ' if gpu else 'WARNING'}  GPU {'found' if gpu else 'not found: activate the same Python setup you trained with'}")
    return all(ok for _, ok in checks)


def back_up():
    if not BACKUP_CSV.exists():
        shutil.copy2(CSV, BACKUP_CSV)
    for src, dst in [
        (ROOT / "weights", ROOT / "weights_buggy_run"),
        (ROOT / "research_paper" / "results", ROOT / "research_paper" / "results_buggy_run"),
    ]:
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)
            print("Backed up", src.name, "->", dst.name)


def extract(ffmpeg, video, start, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.wav")
    cmd = [ffmpeg, "-y", "-ss", str(start), "-i", str(video), "-t", str(CLIP_SECONDS),
           "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(part)]
    done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if done.returncode != 0 or not part.exists():
        return False
    os.replace(part, out)
    return True


def identity_split(df):
    people = [people_in(s) for s in df["source_video"]]
    everyone = sorted(set().union(*people))
    train_ids, temp_ids = train_test_split(everyone, test_size=0.30, random_state=SEED)
    val_ids, test_ids = train_test_split(temp_ids, test_size=0.50, random_state=SEED)
    split_of = {**{i: "train" for i in train_ids}, **{i: "val" for i in val_ids},
                **{i: "test" for i in test_ids}}

    df["split"] = [split_of[i] for i in df["identity"]]
    clean = [all(split_of[x] == split_of[i] for x in ids) for ids, i in zip(people, df["identity"])]
    df = df[clean]

    train = df[df["split"] == "train"]
    real = train.loc[train["label"] == "real", "video_id"].unique()
    fake = train.loc[train["label"] == "fake", "video_id"].unique()
    keep = np.random.RandomState(SEED).choice(fake, size=min(len(fake), 2 * len(real)), replace=False)
    keep = set(real) | set(keep)
    df = df[(df["split"] != "train") | df["video_id"].isin(keep)].copy()

    seen = {}
    for split, source in zip(df["split"], df["source_video"]):
        for person in people_in(source):
            assert seen.setdefault(person, split) == split, f"{person} is in two splits"
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["identity", "video"], default="identity")
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "datasets" / "FakeAVCeleb_v1.2" / "FakeAVCeleb_v1.2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run:
        stop_if_original_repo()

    source_csv = BACKUP_CSV if BACKUP_CSV.exists() else CSV
    df = pd.read_csv(source_csv)
    df["identity"] = df["source_video"].map(lambda s: posix(s).split("/")[-2])
    

    if args.split == "identity":
        source_paths = df["source_video"].map(posix)
        filenames = source_paths.str.split("/").str[-1]

        exclude_unverified_category_c = (
            source_paths.str.startswith("FakeVideo-RealAudio/") &
            ~filenames.str.contains(r"id\d{5}", regex=True)
        )

        excluded_videos = df.loc[
            exclude_unverified_category_c, "source_video"
        ].nunique()

        excluded_rows = int(exclude_unverified_category_c.sum())

        print(
            f"\nExcluding {excluded_videos} Category C videos "
            f"without a verified target ID ({excluded_rows} samples)."
        )

        df = df.loc[~exclude_unverified_category_c].copy()
        df = identity_split(df)    

    kind = df["source_video"].map(lambda s: posix(s).split("/")[0])
    print("\nVideos per split")
    print(df.groupby(["split", "label"])["video_id"].nunique().unstack())
    print("\nVideos per split and type")
    print(df.groupby(["split", kind])["video_id"].nunique().unstack().T)
    print("\nSamples per split")
    print(df.groupby(["split", "label"]).size().unstack())

    ffmpeg = find_ffmpeg()
    ready = ready_check(df, args.dataset, ffmpeg)

    if args.dry_run:
        print("\nDry run: nothing was written.")
        return
    if not ready:
        raise SystemExit("Fix the MISSING items above first. Nothing was written.")

    back_up()

    df["audio_name"] = [f"v{v:05d}_clip{c}.wav" for v, c in zip(df["video_id"], df["audio_clip_index"])]
    df["audio_path"] = [str(Path("processed_audio") / lab / name)
                        for lab, name in zip(df["label"], df["audio_name"])]

    clips = df.drop_duplicates("audio_path")
    failed = []
    for i, row in enumerate(clips.itertuples(), 1):
        out = ROOT / posix(row.audio_path)
        if not out.exists():
            video = args.dataset / posix(row.source_video)
            if not video.exists() or not extract(ffmpeg, video, row.audio_timestamp, out):
                failed.append(str(video))
        if i % 500 == 0 or i == len(clips):
            print(f"audio {i}/{len(clips)}  failed: {len(failed)}")

    if failed:
        raise SystemExit(f"{len(failed)} clips failed, CSV not changed. First one: {failed[0]}")

    assert df.groupby("audio_path")["source_video"].nunique().max() == 1
    df.drop(columns=["identity"]).to_csv(CSV, index=False)
    print("\nWritten:", CSV)
    print("Next: python -m training.train_fusion")


if __name__ == "__main__":
    main()
