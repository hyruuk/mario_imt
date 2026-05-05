#!/usr/bin/env python
"""bidsify.py -- Convert sourcedata to BIDS for the Mario EEG dataset.

Mirrors the structure of the Courtois Neuromod Mario dataset:
    bids/
      dataset_description.json
      participants.tsv / participants.json
      task-mario_eeg.json
      sub-XX/ses-XXX/eeg/    BrainVision EEG + sidecars + events.tsv
      sub-XX/ses-XXX/gamelogs/   .bk2 replay files

The two source subject IDs (PsychoPy and LSL recorders use different schemes)
are merged into a single BIDS subject via SUBJECT_MAP / SESSION_MAP below.
Adjust those mappings if more subjects are added.

Usage:
    python bidsify.py --sourcedata sourcedata --output bids
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import pyxdf
import mne
from mne_bids import BIDSPath, write_raw_bids


# ---------------------------------------------------------------------------
# Mapping of source folder names to BIDS subject / session IDs.
# Add entries here as more participants are recorded.
# ---------------------------------------------------------------------------
SUBJECT_MAP = {
    "sub-P001": "01",
    "sub-01": "01",
}
SESSION_MAP = {
    "ses-S001": "001",
    "ses-001": "001",
}

TASK_NAME = "mario"
DEFAULT_LINE_FREQ = 50.0  # Hz, mains frequency in France


# ---------------------------------------------------------------------------
# XDF -> MNE Raw
# ---------------------------------------------------------------------------
def _stream_type(stream):
    info = stream.get("info", {})
    typ = info.get("type")
    return (typ[0] if typ else "").lower()


def _stream_name(stream):
    info = stream.get("info", {})
    name = info.get("name")
    return (name[0] if name else "").lower()


def xdf_to_raw(xdf_path, line_freq=DEFAULT_LINE_FREQ):
    """Load an XDF file and return an mne.io.RawArray with annotations.

    Picks the highest-rate stream of type "EEG" (falls back to highest rate).
    Marker streams are converted to annotations with onsets relative to the
    first EEG sample.
    """
    streams, _header = pyxdf.load_xdf(str(xdf_path))

    eeg_streams, marker_streams = [], []
    for s in streams:
        t = _stream_type(s)
        if t == "eeg":
            eeg_streams.append(s)
        elif t in ("markers", "marker"):
            marker_streams.append(s)

    if not eeg_streams:
        # Fallback: pick the highest-srate stream
        srates = [float(s["info"]["nominal_srate"][0]) for s in streams]
        eeg_streams = [streams[int(np.argmax(srates))]]

    # If multiple EEG streams, take the one with most samples
    eeg_stream = max(eeg_streams, key=lambda s: len(s["time_stamps"]))

    sfreq = float(eeg_stream["info"]["nominal_srate"][0])
    n_channels = int(eeg_stream["info"]["channel_count"][0])

    ch_names, ch_types, ch_units = [], [], []
    try:
        chans = eeg_stream["info"]["desc"][0]["channels"][0]["channel"]
        for ch in chans:
            ch_names.append(ch["label"][0])
            t = ch.get("type", ["eeg"])[0].lower()
            ch_types.append(t if t in ("eeg", "eog", "ecg", "emg", "misc") else "eeg")
            unit = ch.get("unit", ["microvolts"])[0].lower()
            ch_units.append(unit)
    except (KeyError, IndexError, TypeError):
        ch_names = [f"EEG{i + 1:03d}" for i in range(n_channels)]
        ch_types = ["eeg"] * n_channels
        ch_units = ["microvolts"] * n_channels

    if len(ch_names) != n_channels:
        ch_names = [f"EEG{i + 1:03d}" for i in range(n_channels)]
        ch_types = ["eeg"] * n_channels
        ch_units = ["microvolts"] * n_channels

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    info["line_freq"] = line_freq

    data = np.asarray(eeg_stream["time_series"], dtype=float).T  # (n_chan, n_samp)

    # Convert to volts: MNE expects volts for EEG. Detect microvolt-scale units
    # or large amplitudes and scale accordingly.
    if any("micro" in u or u in ("uv", "µv") for u in ch_units):
        data = data * 1e-6
    elif np.nanmax(np.abs(data)) > 1.0:
        data = data * 1e-6

    raw = mne.io.RawArray(data, info, verbose="WARNING")

    # Convert markers to annotations
    eeg_t0 = float(eeg_stream["time_stamps"][0])
    onsets, descs = [], []
    for ms in marker_streams:
        for t, m in zip(ms["time_stamps"], ms["time_series"]):
            label = m[0] if isinstance(m, (list, tuple, np.ndarray)) and len(m) else str(m)
            onsets.append(float(t) - eeg_t0)
            descs.append(str(label))
    if onsets:
        raw.set_annotations(
            mne.Annotations(onset=onsets, duration=[0.0] * len(onsets), description=descs)
        )

    # Stash the LSL t0 so we can align events.tsv onsets later
    raw._mario_lsl_t0 = eeg_t0
    raw._mario_lsl_t_end = float(eeg_stream["time_stamps"][-1])
    return raw


# ---------------------------------------------------------------------------
# bk2 / events handling
# ---------------------------------------------------------------------------
SRC_BK2_RE = re.compile(
    r"(?P<sub>sub-[A-Za-z0-9]+)_(?P<ses>ses-[A-Za-z0-9]+)_[0-9-]+"
    r"_[^_]+_Level(?P<world>[0-9])-(?P<level>[0-9])_(?P<rep>[0-9]{3})\.bk2"
)


def rewrite_stim_path(src_path, bids_sub, bids_ses):
    """Convert a sourcedata bk2 path into the BIDS gamelogs path."""
    if not isinstance(src_path, str):
        return src_path
    base = os.path.basename(src_path)
    m = SRC_BK2_RE.match(base)
    if not m:
        return src_path
    return (
        f"{bids_sub}/{bids_ses}/gamelogs/"
        f"{bids_sub}_{bids_ses}_task-{TASK_NAME}"
        f"_level-w{m['world']}l{m['level']}_rep-{m['rep']}.bk2"
    )


def process_events_file(src_evt, dst_evt, gamelogs_out, src_session_dir,
                        bids_sub, bids_ses, lsl_t0=None):
    """Read source events.tsv, rewrite stim_file paths, copy referenced bk2 files.

    If `lsl_t0` is provided, it is subtracted from the `sample` column to set
    the BIDS `onset` (seconds from start of EEG recording). Otherwise the
    original `onset` column (seconds from PsychoPy run start) is preserved.
    """
    df = pd.read_csv(src_evt, sep="\t")

    # Drop the unnamed leading index column if present
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]

    # Rewrite stim_file paths to BIDS-relative gamelogs paths
    df["stim_file"] = df["stim_file"].apply(
        lambda s: rewrite_stim_path(s, bids_sub, bids_ses)
    )

    # questionnaire / fixation / keypress rows have no stim file or level
    quest_mask = df["trial_type"] != "gym-retro_game"
    df.loc[quest_mask, "stim_file"] = "n/a"
    if "level" in df.columns:
        df.loc[quest_mask, "level"] = "n/a"

    # Realign onset to EEG start when we have the LSL t0 and a sample column
    if lsl_t0 is not None and "sample" in df.columns:
        sample = pd.to_numeric(df["sample"], errors="coerce")
        df["onset"] = (sample - lsl_t0).round(6)

    # Reorder columns: BIDS wants onset, duration first
    front = [c for c in ("onset", "duration") if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest]

    df.to_csv(dst_evt, sep="\t", index=False, na_rep="n/a")

    # Copy referenced bk2 files into gamelogs/
    gamelogs_out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for s in df["stim_file"]:
        if not (isinstance(s, str) and s.endswith(".bk2")):
            continue
        new_name = os.path.basename(s)
        m = re.match(
            r"(sub-[A-Za-z0-9]+)_(ses-[A-Za-z0-9]+)_task-mario"
            r"_level-w(?P<w>[0-9])l(?P<l>[0-9])_rep-(?P<r>[0-9]{3})\.bk2",
            new_name,
        )
        if not m:
            continue
        candidates = list(
            src_session_dir.glob(
                f"*_SuperMarioBros-Nes_Level{m['w']}-{m['l']}_{m['r']}.bk2"
            )
        )
        if not candidates:
            print(f"    WARNING: no source bk2 for {new_name}")
            continue
        dst_path = gamelogs_out / new_name
        if not dst_path.exists():
            shutil.copyfile(candidates[0], dst_path)
            copied += 1
    return copied


# ---------------------------------------------------------------------------
# Source data discovery
# ---------------------------------------------------------------------------
def discover_source(sourcedata):
    """Walk sourcedata and group by BIDS (subject, session)."""
    grouped = {}
    for sub_dir in sorted(Path(sourcedata).iterdir()):
        if not sub_dir.is_dir():
            continue
        bids_sub = SUBJECT_MAP.get(sub_dir.name)
        if bids_sub is None:
            print(f"Skipping unmapped subject: {sub_dir.name}")
            continue
        for ses_dir in sorted(sub_dir.iterdir()):
            if not ses_dir.is_dir():
                continue
            bids_ses = SESSION_MAP.get(ses_dir.name)
            if bids_ses is None:
                print(f"Skipping unmapped session: {ses_dir}")
                continue
            entry = grouped.setdefault((bids_sub, bids_ses), {})
            if (ses_dir / "eeg").exists():
                entry["eeg_dir"] = ses_dir / "eeg"
            else:
                entry["task_dir"] = ses_dir
    return grouped


# ---------------------------------------------------------------------------
# Top-level metadata
# ---------------------------------------------------------------------------
def write_dataset_description(bids_root):
    out = bids_root / "dataset_description.json"
    if out.exists():
        return
    out.write_text(json.dumps({
        "Name": "mario_imt -- Mario EEG dataset",
        "BIDSVersion": "1.8.0",
        "DatasetType": "raw",
        "Authors": ["IMT Atlantique"],
        "ReferencesAndLinks": [
            "Modeled after the Courtois Neuromod Mario sub-dataset"
        ],
    }, indent=4))


def write_participants(bids_root, subjects):
    df = pd.DataFrame({"participant_id": [f"sub-{s}" for s in sorted(set(subjects))]})
    df.to_csv(bids_root / "participants.tsv", sep="\t", index=False)
    (bids_root / "participants.json").write_text(json.dumps({
        "participant_id": {"Description": "Unique participant identifier"},
    }, indent=4))


def write_task_metadata(bids_root, task_name=TASK_NAME):
    """Top-level task-mario_eeg.json placeholder."""
    out = bids_root / f"task-{task_name}_eeg.json"
    if out.exists():
        return
    out.write_text(json.dumps({
        "TaskName": task_name,
        "TaskDescription": (
            "Subjects play levels of Super Mario Bros (NES) via gym-retro "
            "while EEG is recorded with LSL."
        ),
        "Instructions": "Play through the assigned Mario levels.",
    }, indent=4))


def write_readme(bids_root):
    out = bids_root / "README"
    if out.exists():
        return
    out.write_text(
        "mario_imt EEG dataset -- BIDSified from sourcedata/.\n"
        "Generated by code/bidsify/bidsify.py.\n\n"
        "Per session, each EEG run is paired with a task_stimuli events.tsv "
        "and the .bk2 replays it references (placed in gamelogs/).\n"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_run(name):
    m = re.search(r"run-(\d+)", name)
    return int(m.group(1)) if m else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sourcedata", default="sourcedata", type=Path)
    parser.add_argument("--output", default="bids", type=Path)
    parser.add_argument("--line-freq", default=DEFAULT_LINE_FREQ, type=float)
    parser.add_argument("--no-align", action="store_true",
                        help="Do not realign event onsets to EEG t0 even if "
                             "the events.tsv has a sample column.")
    args = parser.parse_args()

    sourcedata = args.sourcedata.resolve()
    bids_root = args.output.resolve()
    bids_root.mkdir(parents=True, exist_ok=True)

    write_dataset_description(bids_root)
    write_task_metadata(bids_root)
    write_readme(bids_root)

    grouped = discover_source(sourcedata)
    if not grouped:
        print(f"No source data found under {sourcedata}")
        return

    seen_subjects = set()
    for (bids_sub_id, bids_ses_id), dirs in grouped.items():
        bids_sub = f"sub-{bids_sub_id}"
        bids_ses = f"ses-{bids_ses_id}"
        seen_subjects.add(bids_sub_id)

        print(f"\n=== {bids_sub}/{bids_ses} ===")
        ses_root = bids_root / bids_sub / bids_ses
        eeg_out = ses_root / "eeg"
        gamelogs_out = ses_root / "gamelogs"
        eeg_out.mkdir(parents=True, exist_ok=True)

        eeg_dir = dirs.get("eeg_dir")
        task_dir = dirs.get("task_dir")

        # 1) Convert each EEG XDF and remember its LSL t0 for alignment
        run_t0 = {}
        if eeg_dir is not None:
            for xdf in sorted(eeg_dir.glob("*_eeg.xdf")):
                run = parse_run(xdf.name)
                if run is None:
                    print(f"  Could not parse run from {xdf.name}, skipping.")
                    continue
                print(f"  EEG run-{run:02d}  <-  {xdf.name}")
                raw = xdf_to_raw(xdf, line_freq=args.line_freq)
                run_t0[run] = getattr(raw, "_mario_lsl_t0", None)

                bids_path = BIDSPath(
                    subject=bids_sub_id,
                    session=bids_ses_id,
                    task=TASK_NAME,
                    run=f"{run:02d}",
                    datatype="eeg",
                    root=bids_root,
                )
                write_raw_bids(
                    raw,
                    bids_path,
                    overwrite=True,
                    allow_preload=True,
                    format="BrainVision",
                    verbose="WARNING",
                )
        else:
            print("  (no EEG dir for this session)")

        # 2) Process events.tsv files and copy the bk2 files they reference
        if task_dir is not None:
            for evt in sorted(task_dir.glob("*_task-mario_run-*_events.tsv")):
                run = parse_run(evt.name)
                if run is None:
                    continue
                dst_name = (f"{bids_sub}_{bids_ses}_task-{TASK_NAME}"
                            f"_run-{run:02d}_events.tsv")
                dst = eeg_out / dst_name
                t0 = None if args.no_align else run_t0.get(run)
                n_copied = process_events_file(
                    evt, dst, gamelogs_out, task_dir,
                    bids_sub=bids_sub, bids_ses=bids_ses, lsl_t0=t0,
                )
                tag = f"(aligned to EEG t0={t0:.3f})" if t0 else "(onsets unchanged)"
                print(f"  events run-{run:02d}: {dst.name}  "
                      f"-- {n_copied} bk2 copied {tag}")
        else:
            print("  (no task_stimuli dir for this session)")

    write_participants(bids_root, seen_subjects)
    print("\nDone.")


if __name__ == "__main__":
    main()
