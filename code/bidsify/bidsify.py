#!/usr/bin/env python
"""bidsify.py -- Convert sourcedata to BIDS for the IMT Mario EEG dataset.

Layout produced (per session):

    bids/
      dataset_description.json
      participants.tsv / participants.json
      task-mario_eeg.json
      sub-XX/ses-XXX/eeg/
          sub-XX_ses-XXX_task-mario_run-NN_eeg.fif
          sub-XX_ses-XXX_task-mario_run-NN_eeg.json
          sub-XX_ses-XXX_task-mario_run-NN_channels.tsv
          sub-XX_ses-XXX_task-mario_run-NN_events.tsv
      sub-XX/ses-XXX/gamelogs/
          sub-XX_ses-XXX_task-mario_level-w<W>l<L>_rep-NNN.bk2

Hardware: g.tec g.Nautilus PRO (8 ch, 250 Hz) with g.SAHARA Hybrid dry
electrodes.

The EEG file is the time-base ground truth. `events.tsv` is built from the
LSL "task_stimuli" Markers stream (which shares the EEG clock) and contains
three trial types:
  - gym-retro_game  (one per code-2 trigger; stim_file/level/duration looked
                    up from the matching PsychoPy events row by rep order)
  - fixation_cross  (one per short consecutive run of code-3 triggers)
  - frame           (one per remaining trigger -- the per-frame ticks)
All trigger events are also attached to the FIF as `raw.annotations`.

Usage:
    uv run python code/bidsify/bidsify.py \
        --sourcedata sourcedata --output bids [--overwrite]
"""

import argparse
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import pyxdf
import mne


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

# ---------------------------------------------------------------------------
# Hardware constants -- g.tec g.Nautilus PRO 8 + g.SAHARA Hybrid (dry).
# ---------------------------------------------------------------------------
TASK_NAME = "mario"
DEFAULT_LINE_FREQ = 50.0  # Hz, mains frequency in France

EEG_CH_NAMES = ["Fz", "Cz", "P3", "Pz", "P4", "PO7", "PO8", "Oz"]
EEG_CH_TYPES = ["eeg"] * len(EEG_CH_NAMES)
EXTRA_CH_NAME = "Counter"   # 9th channel from g.Nautilus is a sample counter
EXTRA_CH_TYPE = "misc"

NOMINAL_SFREQ = 250.0       # g.Nautilus PRO default
HW_MANUFACTURER = "g.tec medical engineering GmbH"
HW_MODEL = "g.Nautilus PRO"
CAP_MANUFACTURER = "g.tec medical engineering GmbH"
CAP_MODEL = "g.SAHARA Hybrid (dry)"
HW_FILTERS = {
    "HighpassFilter": {"CutoffFrequency": 0.1},
    "LowpassFilter": {"CutoffFrequency": 100.0},
}
EEG_REFERENCE = "single electrode reference (g.Nautilus REF input)"
EEG_GROUND = "g.Nautilus GND input"

# ---------------------------------------------------------------------------
# LSL trigger semantics (task_stimuli marker stream)
# ---------------------------------------------------------------------------
# Code 2  -> gym-retro_game start (one per Mario rep)
# Code 3  -> fixation_cross marker. Fired in tight runs of a few markers
#            spanning ~the fixation duration. Each *short* run = one fixation.
# All other codes -> per-frame triggers (`frame` events). Includes the per-
#            frame counter that cycles through 16-255 during gameplay, plus
#            the long code-3 bursts at the end of the run.
GYM_CODE = 2
FIX_CODE = 3
FIX_MAX_DURATION = 5.0  # seconds; longer code-3 runs are treated as frames



# ---------------------------------------------------------------------------
# XDF -> MNE Raw
# ---------------------------------------------------------------------------
def _stream_type(stream):
    typ = stream.get("info", {}).get("type")
    return (typ[0] if typ else "").lower()


def _autoscale_to_volts(data):
    """Detect amplitude scale and convert to volts (MNE convention)."""
    peak = float(np.nanmax(np.abs(data)))
    if peak < 1.0:
        return data, 1.0           # already in volts
    if peak < 1e3:
        return data * 1e-6, 1e-6   # microvolts
    if peak < 1e7:
        return data * 1e-9, 1e-9   # nanovolts (g.Nautilus default LSL stream)
    return data * 1e-12, 1e-12     # picovolts (very unlikely)


def xdf_to_raw(xdf_path, line_freq=DEFAULT_LINE_FREQ):
    """Load an XDF file and return (raw, marker_events_df, lsl_t0)."""
    streams, _header = pyxdf.load_xdf(str(xdf_path))

    eeg_streams = [s for s in streams if _stream_type(s) == "eeg"]
    marker_streams = [s for s in streams if _stream_type(s) in ("markers", "marker")]
    if not eeg_streams:
        raise RuntimeError(f"No EEG stream found in {xdf_path}")
    eeg_stream = max(eeg_streams, key=lambda s: len(s["time_stamps"]))

    sfreq = float(eeg_stream["info"]["nominal_srate"][0])
    n_channels = int(eeg_stream["info"]["channel_count"][0])
    eeg_t0 = float(eeg_stream["time_stamps"][0])

    # Build channel layout: 8 named EEG + extra channels (e.g. counter).
    if n_channels < len(EEG_CH_NAMES):
        raise RuntimeError(
            f"Stream has {n_channels} channels but {len(EEG_CH_NAMES)} EEG names "
            f"are configured ({EEG_CH_NAMES})."
        )
    ch_names = list(EEG_CH_NAMES)
    ch_types = list(EEG_CH_TYPES)
    for i in range(len(EEG_CH_NAMES), n_channels):
        ch_names.append(EXTRA_CH_NAME if i == 8 else f"AUX{i - len(EEG_CH_NAMES) + 1}")
        ch_types.append(EXTRA_CH_TYPE)

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    info["line_freq"] = line_freq

    # Set montage on the named EEG channels (positions in head coord system)
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage, match_case=False, on_missing="warn")

    data = np.asarray(eeg_stream["time_series"], dtype=float).T  # (n_chan, n_samp)
    eeg_block, scale = _autoscale_to_volts(data[: len(EEG_CH_NAMES)])
    data[: len(EEG_CH_NAMES)] = eeg_block

    raw = mne.io.RawArray(data, info, verbose="WARNING")

    # Stamp the recording date with the LSL t0 (interpreted as Unix time when
    # LSL is wall-clock-synchronised). Falls back silently if the value is not
    # a plausible epoch.
    try:
        raw.set_meas_date(datetime.fromtimestamp(eeg_t0, tz=timezone.utc))
    except (OverflowError, OSError, ValueError):
        pass

    # ---- LSL markers ----------------------------------------------------
    # Markers share the EEG stream's clock, so onsets relative to the first
    # EEG sample are directly comparable to FIF samples. We:
    #   1. attach them all as raw.annotations (so they survive in the FIF);
    #   2. return the (time, code) arrays so caller can build events.tsv.
    onsets, descs, codes = [], [], []
    for ms in marker_streams:
        stream_name = ms["info"]["name"][0]
        for t, m in zip(ms["time_stamps"], ms["time_series"]):
            val = m[0] if isinstance(m, (list, tuple, np.ndarray)) and len(m) else m
            onsets.append(float(t) - eeg_t0)
            descs.append(f"trigger/{stream_name}/{val}")
            try:
                codes.append(int(val))
            except (TypeError, ValueError):
                codes.append(None)
    if onsets:
        raw.set_annotations(mne.Annotations(
            onset=onsets, duration=[0.0] * len(onsets), description=descs,
        ))

    marker_times = np.asarray(onsets, dtype=float)
    marker_codes = np.asarray(codes)
    return raw, marker_times, marker_codes, scale


# ---------------------------------------------------------------------------
# .bk2 / events handling
# ---------------------------------------------------------------------------
SRC_BK2_RE = re.compile(
    r"(?P<sub>sub-[A-Za-z0-9]+)_(?P<ses>ses-[A-Za-z0-9]+)_[0-9-]+"
    r"_[^_]+_Level(?P<world>[0-9])-(?P<level>[0-9])_(?P<rep>[0-9]{3})\.bk2"
)


def rewrite_stim_path(src_path, bids_sub, bids_ses):
    if not isinstance(src_path, str):
        return src_path
    m = SRC_BK2_RE.match(os.path.basename(src_path))
    if not m:
        return src_path
    return (
        f"{bids_sub}/{bids_ses}/gamelogs/"
        f"{bids_sub}_{bids_ses}_task-{TASK_NAME}"
        f"_level-w{m['world']}l{m['level']}_rep-{m['rep']}.bk2"
    )


def load_psychopy_games(src_evt, bids_sub, bids_ses):
    """Return only the gym-retro_game rows from the source PsychoPy events.tsv.

    Used to look up `stim_file`, `level`, `duration`, and `nframes` for each
    gym-retro rep (matched by order against the LSL `code 2` triggers).
    PsychoPy onsets themselves are discarded -- LSL is the ground truth.
    """
    df = pd.read_csv(src_evt, sep="\t")
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    df = df[df["trial_type"] == "gym-retro_game"].reset_index(drop=True)
    df["stim_file"] = df["stim_file"].apply(
        lambda s: rewrite_stim_path(s, bids_sub, bids_ses)
    )
    return df


def _identify_fixation_runs(marker_codes, marker_times, max_duration=FIX_MAX_DURATION):
    """Return [(start_idx, end_idx_exclusive), ...] for short code-3 runs."""
    runs = []
    i = 0
    while i < len(marker_codes):
        if marker_codes[i] == FIX_CODE:
            j = i
            while j < len(marker_codes) and marker_codes[j] == FIX_CODE:
                j += 1
            if (marker_times[j - 1] - marker_times[i]) <= max_duration:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _detect_cycle_length(frame_codes):
    """Infer the per-frame counter modulus from observed codes.

    Assumes the counter cycles through a contiguous range [lo .. hi]. Cycle
    length = hi - lo + 1. Robust to dropped triggers as long as at least one
    observation lands at lo and at least one at hi (true once a rep covers
    one full cycle).
    """
    if len(frame_codes) < 2:
        return None
    valid = frame_codes[~pd.isna(frame_codes)].astype(int)
    if len(valid) < 2:
        return None
    return int(valid.max() - valid.min() + 1)


def _gap_in_cycle(prev_code, curr_code, cycle_length):
    """Number of frames between two consecutive observed codes.

    Returns 1 if no drop, k>1 if (k-1) codes were dropped between them.
    """
    diff = ((int(curr_code) - int(prev_code) - 1) % cycle_length) + 1
    return diff


def _build_rep_frames(rep_marker_indices, marker_times, marker_codes,
                      cycle_length, nframes, level, stim_file):
    """Walk the per-frame markers of one rep, interpolating dropped frames.

    Returns (rows, n_dropped). `rows` are dicts ready for the events.tsv;
    `n_dropped` counts the frames that were inserted via interpolation
    (linear in time between the surrounding observed triggers).
    """
    rows, n_dropped = [], 0
    if not rep_marker_indices:
        return rows, n_dropped

    prev_t = None
    prev_code = None
    frame_idx = 0
    for k in rep_marker_indices:
        t = float(marker_times[k])
        code = int(marker_codes[k]) if marker_codes[k] is not None else None

        # Detect dropped triggers between prev_code and code via cycle math
        if prev_code is not None and code is not None and cycle_length:
            step = _gap_in_cycle(prev_code, code, cycle_length)
            for s in range(1, step):
                if nframes is not None and frame_idx >= nframes:
                    break
                interp_t = prev_t + (t - prev_t) * s / step
                rows.append({
                    "onset": interp_t,
                    "trial_type": "frame",
                    "value": frame_idx,
                    "level": level,
                    "stim_file": stim_file,
                    "_interpolated": True,
                })
                frame_idx += 1
                n_dropped += 1

        if nframes is not None and frame_idx >= nframes:
            # Trailing markers past the rep (end-of-rep flags etc.)
            break
        rows.append({
            "onset": t,
            "trial_type": "frame",
            "value": frame_idx,
            "level": level,
            "stim_file": stim_file,
            "_interpolated": False,
        })
        frame_idx += 1
        prev_t, prev_code = t, code

    return rows, n_dropped


def _fill_frame_durations(rows, end_time, fallback):
    """Set each frame row's duration = onset of next frame - onset of this one.

    `rows` must be a list of dicts in chronological order, all with the same
    rep. The last frame uses (end_time - last_onset) if positive, else the
    fallback (median observed interval, typically 1/60 s).
    """
    if not rows:
        return
    onsets = np.array([r["onset"] for r in rows], dtype=float)
    diffs = np.diff(onsets)
    for i, d in enumerate(diffs):
        rows[i]["duration"] = float(d)
    last_d = end_time - onsets[-1] if (end_time and end_time > onsets[-1]) else fallback
    rows[-1]["duration"] = float(last_d)


def build_lsl_events_tsv(marker_times, marker_codes, psy_games):
    """Build events.tsv from LSL triggers + per-rep PsychoPy metadata.

    Three trial types are emitted:
      - gym-retro_game  one per `code 2`. `stim_file`, `level`, and
        `duration` come from the matching PsychoPy row (matched by rep
        order). `value` is the recovered frame count for the rep
        (observed + interpolated; should equal the bk2's `nframes`).
      - fixation_cross  one per short consecutive run of `code 3`, spanning
        the run's first→last marker.
      - frame           one per per-frame trigger inside a gym-retro_game.
        `value` is the recovered within-rep frame index (0..nframes-1),
        NOT the raw cycling LSL code; missing frames are interpolated in
        time between the surrounding observed triggers. `duration` of each
        frame is the gap to the next frame's onset (last frame: gap to the
        next event in the rep, or the median frame interval as fallback).
        Markers outside any rep (run-start codes 0/1, end-of-experiment
        code-3 bursts, late tail markers beyond the rep's nframes) are
        skipped here -- they remain available via `raw.annotations` on the
        FIF.

    The cycling-counter modulus is auto-detected from observed codes
    (max - min + 1), so any cycle length (4, 8, 240, ...) works as long as
    the run covers at least one full cycle.

    Parameters
    ----------
    marker_times : 1-D ndarray of float, seconds relative to first EEG sample
    marker_codes : 1-D ndarray of int (or object) trigger values
    psy_games : DataFrame with ['stim_file', 'level', 'duration', 'nframes']
        rows in the order they were played; matched to gym-retro_game starts
        by index.
    """
    n_markers = len(marker_codes)
    gym_starts = np.where(marker_codes == GYM_CODE)[0]
    if len(gym_starts) != len(psy_games):
        print(f"    WARNING: {len(gym_starts)} LSL gym-retro starts vs "
              f"{len(psy_games)} PsychoPy gym-retro rows; matching by min length")

    fix_runs = _identify_fixation_runs(marker_codes, marker_times)
    fix_marker_indices = {k for s, e in fix_runs for k in range(s, e)}

    # Auto-detect counter modulus from frame markers strictly between two
    # consecutive code-2s. This window is guaranteed to be inside a rep, so
    # sparse end-of-experiment markers (codes 0/1, long code-3 bursts past
    # the last rep) can't contaminate the min/max.
    in_rep_frame_codes = []
    for i in range(len(gym_starts) - 1):
        start, end = gym_starts[i], gym_starts[i + 1]
        for k in range(start + 1, end):
            if k in fix_marker_indices or marker_codes[k] == GYM_CODE:
                continue
            if marker_codes[k] is not None:
                in_rep_frame_codes.append(marker_codes[k])
    cycle_length = _detect_cycle_length(np.asarray(in_rep_frame_codes))

    rows = []
    total_dropped = 0

    # ---- gym-retro_game + per-rep frame events --------------------------
    for i, start in enumerate(gym_starts):
        psy = psy_games.iloc[i] if i < len(psy_games) else None
        nframes = (
            int(psy["nframes"]) if psy is not None and not pd.isna(psy["nframes"])
            else None
        )
        level = psy["level"] if psy is not None else "n/a"
        stim_file = psy["stim_file"] if psy is not None else "n/a"
        end = gym_starts[i + 1] if i + 1 < len(gym_starts) else n_markers

        # Per-frame marker indices within this rep (skip fixation markers
        # and the next gym-retro_game start)
        rep_marker_indices = [
            k for k in range(start + 1, end)
            if k not in fix_marker_indices and marker_codes[k] != GYM_CODE
        ]
        frame_rows, n_dropped = _build_rep_frames(
            rep_marker_indices, marker_times, marker_codes,
            cycle_length, nframes, level, stim_file,
        )
        total_dropped += n_dropped

        # Compute durations from inter-frame gaps
        if frame_rows:
            # Median interval as fallback for the last frame
            onsets = np.array([r["onset"] for r in frame_rows])
            diffs = np.diff(onsets)
            fallback = float(np.median(diffs)) if len(diffs) else (1.0 / 60.0)
            # End time = next gym-retro_game start, or fixation start, or
            # last marker time + fallback
            end_time = float(marker_times[end]) if end < n_markers else (
                onsets[-1] + fallback
            )
            _fill_frame_durations(frame_rows, end_time, fallback)
        rows.extend(frame_rows)

        rows.append({
            "onset": float(marker_times[start]),
            "duration": float(psy["duration"]) if psy is not None else float("nan"),
            "trial_type": "gym-retro_game",
            "value": len(frame_rows),  # recovered frame count for this rep
            "level": level,
            "stim_file": stim_file,
            "_interpolated": False,
        })

    # ---- fixation_cross --------------------------------------------------
    for s, e in fix_runs:
        t0, t1 = float(marker_times[s]), float(marker_times[e - 1])
        rows.append({
            "onset": t0,
            "duration": t1 - t0,
            "trial_type": "fixation_cross",
            "value": int(e - s),  # number of code-3 markers in the run
            "level": "n/a",
            "stim_file": "n/a",
            "_interpolated": False,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df, cycle_length, total_dropped

    df["onset"] = df["onset"].astype(float).round(6)
    df["duration"] = df["duration"].astype(float).round(6)
    df["value"] = df["value"].astype("Int64")
    df = df.sort_values("onset", kind="mergesort").reset_index(drop=True)
    # Drop the internal helper column before returning
    df = df.drop(columns=["_interpolated"])
    df = df[["onset", "duration", "trial_type", "value", "level", "stim_file"]]
    return df, cycle_length, total_dropped


def copy_bk2_files(events_df, gamelogs_out, src_session_dir):
    """Copy each .bk2 referenced by the events into gamelogs/."""
    gamelogs_out.mkdir(parents=True, exist_ok=True)
    copied = 0
    if "stim_file" not in events_df.columns:
        return copied
    seen = set()
    for s in events_df["stim_file"]:
        if not (isinstance(s, str) and s.endswith(".bk2")):
            continue
        new_name = os.path.basename(s)
        if new_name in seen:
            continue
        seen.add(new_name)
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
# BIDS sidecar writers
# ---------------------------------------------------------------------------
def write_eeg_sidecar(json_path, raw, scale, marker_count, task_name=TASK_NAME):
    info = raw.info
    ch_types = raw.get_channel_types()
    sidecar = {
        "TaskName": task_name,
        "TaskDescription": (
            "Subjects play levels of Super Mario Bros (NES) via gym-retro "
            "while EEG is recorded with LSL."
        ),
        "SamplingFrequency": float(info["sfreq"]),
        "EEGChannelCount": ch_types.count("eeg"),
        "EOGChannelCount": ch_types.count("eog"),
        "ECGChannelCount": ch_types.count("ecg"),
        "EMGChannelCount": ch_types.count("emg"),
        "MiscChannelCount": ch_types.count("misc"),
        "TriggerChannelCount": 0,   # triggers come via LSL markers, not a channel
        "PowerLineFrequency": info["line_freq"],
        "EEGReference": EEG_REFERENCE,
        "EEGGround": EEG_GROUND,
        "SoftwareFilters": "n/a",
        "HardwareFilters": HW_FILTERS,
        "Manufacturer": HW_MANUFACTURER,
        "ManufacturersModelName": HW_MODEL,
        "CapManufacturer": CAP_MANUFACTURER,
        "CapManufacturersModelName": CAP_MODEL,
        "EEGPlacementScheme": "10-20 (subset: Fz, Cz, P3, Pz, P4, PO7, PO8, Oz)",
        "RecordingType": "continuous",
        "RecordingDuration": float(raw.n_times) / float(info["sfreq"]),
        "ElectrodeCouplingType": "dry",
        "EEGChannelScalingFactor": float(scale),
        "MarkerStreamEventCount": int(marker_count),
        "Instructions": "Play through the assigned Mario levels.",
    }
    json_path.write_text(json.dumps(sidecar, indent=4))


def write_channels_tsv(tsv_path, raw):
    types = raw.get_channel_types()
    rows = []
    for name, ch_type in zip(raw.ch_names, types):
        is_eeg = ch_type == "eeg"
        rows.append({
            "name": name,
            "type": "EEG" if is_eeg else ch_type.upper(),
            "units": "V" if is_eeg else "n/a",
            "low_cutoff": HW_FILTERS["HighpassFilter"]["CutoffFrequency"] if is_eeg else "n/a",
            "high_cutoff": HW_FILTERS["LowpassFilter"]["CutoffFrequency"] if is_eeg else "n/a",
            "sampling_frequency": float(raw.info["sfreq"]),
            "status": "good",
        })
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False, na_rep="n/a")


def write_events_tsv(tsv_path, events_df):
    events_df.to_csv(tsv_path, sep="\t", index=False, na_rep="n/a")


# ---------------------------------------------------------------------------
# Top-level metadata
# ---------------------------------------------------------------------------
def write_dataset_description(bids_root, overwrite=False):
    out = bids_root / "dataset_description.json"
    if out.exists() and not overwrite:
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


def write_task_metadata(bids_root, overwrite=False):
    out = bids_root / f"task-{TASK_NAME}_eeg.json"
    if out.exists() and not overwrite:
        return
    out.write_text(json.dumps({
        "TaskName": TASK_NAME,
        "TaskDescription": (
            "Subjects play levels of Super Mario Bros (NES) via gym-retro "
            "while EEG is recorded with LSL."
        ),
        "Instructions": "Play through the assigned Mario levels.",
    }, indent=4))


def write_readme(bids_root, overwrite=False):
    out = bids_root / "README"
    if out.exists() and not overwrite:
        return
    out.write_text(
        "mario_imt EEG dataset -- BIDSified from sourcedata/.\n"
        "Generated by code/bidsify/bidsify.py.\n\n"
        "EEG: g.tec g.Nautilus PRO (8 ch @ 250 Hz) with g.SAHARA Hybrid dry "
        "electrodes (Fz, Cz, P3, Pz, P4, PO7, PO8, Oz). EEG data are stored "
        "as MNE FIF files; sidecars follow BIDS-EEG. Triggers come from the "
        "LSL 'task_stimuli' Markers stream and are merged with the PsychoPy "
        "events into events.tsv.\n"
    )


# ---------------------------------------------------------------------------
# Source data discovery
# ---------------------------------------------------------------------------
def discover_source(sourcedata):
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


def parse_run(name):
    m = re.search(r"run-(\d+)", name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def process_run(bids_root, bids_sub_id, bids_ses_id, run, xdf_path,
                src_evt_path, task_dir, line_freq, overwrite):
    bids_sub = f"sub-{bids_sub_id}"
    bids_ses = f"ses-{bids_ses_id}"
    eeg_out = bids_root / bids_sub / bids_ses / "eeg"
    gamelogs_out = bids_root / bids_sub / bids_ses / "gamelogs"
    eeg_out.mkdir(parents=True, exist_ok=True)

    base = f"{bids_sub}_{bids_ses}_task-{TASK_NAME}_run-{run:02d}"
    fif_path = eeg_out / f"{base}_eeg.fif"
    json_path = eeg_out / f"{base}_eeg.json"
    chans_path = eeg_out / f"{base}_channels.tsv"
    events_path = eeg_out / f"{base}_events.tsv"

    if fif_path.exists() and not overwrite:
        print(f"  run-{run:02d}: {fif_path.name} exists, skipping (use --overwrite)")
        return 0

    print(f"  EEG run-{run:02d}  <-  {xdf_path.name}")
    raw, marker_times, marker_codes, scale = xdf_to_raw(
        xdf_path, line_freq=line_freq
    )

    if src_evt_path is not None:
        psy_games = load_psychopy_games(src_evt_path, bids_sub, bids_ses)
    else:
        psy_games = pd.DataFrame(columns=["stim_file", "level", "duration"])

    events_df, cycle_length, n_dropped = build_lsl_events_tsv(
        marker_times, marker_codes, psy_games
    )

    raw.save(fif_path, overwrite=True, verbose="WARNING")
    write_eeg_sidecar(json_path, raw, scale=scale,
                      marker_count=int(len(marker_times)))
    write_channels_tsv(chans_path, raw)
    write_events_tsv(events_path, events_df)

    n_bk2 = copy_bk2_files(events_df, gamelogs_out, task_dir) if task_dir else 0
    counts = events_df["trial_type"].value_counts().to_dict() if not events_df.empty else {}
    print(f"  events run-{run:02d}: {events_path.name}  -- "
          f"gym-retro_game={counts.get('gym-retro_game', 0)}  "
          f"fixation_cross={counts.get('fixation_cross', 0)}  "
          f"frame={counts.get('frame', 0)}  "
          f"(cycle={cycle_length}, {n_dropped} interpolated, {n_bk2} bk2 copied)")
    return n_bk2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sourcedata", default="sourcedata", type=Path)
    parser.add_argument("--output", default="bids", type=Path)
    parser.add_argument("--line-freq", default=DEFAULT_LINE_FREQ, type=float)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-write existing FIF files and top-level metadata.")
    args = parser.parse_args()

    sourcedata = args.sourcedata.resolve()
    bids_root = args.output.resolve()
    bids_root.mkdir(parents=True, exist_ok=True)

    write_dataset_description(bids_root, overwrite=args.overwrite)
    write_task_metadata(bids_root, overwrite=args.overwrite)
    write_readme(bids_root, overwrite=args.overwrite)

    grouped = discover_source(sourcedata)
    if not grouped:
        print(f"No source data found under {sourcedata}")
        return

    seen_subjects = set()
    for (bids_sub_id, bids_ses_id), dirs in grouped.items():
        seen_subjects.add(bids_sub_id)
        print(f"\n=== sub-{bids_sub_id}/ses-{bids_ses_id} ===")

        eeg_dir = dirs.get("eeg_dir")
        task_dir = dirs.get("task_dir")
        if eeg_dir is None:
            print("  (no EEG dir for this session, skipping)")
            continue

        # Map run -> PsychoPy events.tsv (if any)
        evt_by_run = {}
        if task_dir is not None:
            for evt in sorted(task_dir.glob("*_task-mario_run-*_events.tsv")):
                r = parse_run(evt.name)
                if r is not None:
                    evt_by_run[r] = evt

        for xdf in sorted(eeg_dir.glob("*_eeg.xdf")):
            run = parse_run(xdf.name)
            if run is None:
                print(f"  Could not parse run from {xdf.name}, skipping.")
                continue
            process_run(
                bids_root, bids_sub_id, bids_ses_id, run, xdf,
                evt_by_run.get(run), task_dir,
                line_freq=args.line_freq, overwrite=args.overwrite,
            )

    write_participants(bids_root, seen_subjects)
    print("\nDone.")


if __name__ == "__main__":
    main()
