# mario_imt code

Pipeline for converting raw recordings into a BIDS-EEG dataset and producing
the annotated event files and replay derivatives, mirroring the layout of the
Courtois Neuromod Mario sub-dataset.

## Pipeline order

1. **`bidsify/bidsify.py`** -- read `sourcedata/` (PsychoPy `task_stimuli`
   outputs + LSL `.xdf`) and produce `bids/` with BrainVision EEG, BIDS
   sidecars, `events.tsv` files, and the `.bk2` replays under
   `sub-XX/ses-XXX/gamelogs/`.

2. **`replays/generate_replays.py`** -- replay each `.bk2` to produce, per
   replay, `_variables.json` (frame-by-frame RAM), `_recording.mp4`,
   `_lowlevel.npy`, and `_summary.json`. Requires the `SuperMarioBros-Nes`
   ROM/integration data under `stimuli/` (or `--stimuli /path/to/stimuli`).

3. **`annotations/generate_annotations.py`** -- consume the
   `_variables.json` files and produce `*_desc-annotated_events.tsv` next to
   each `events.tsv` (button presses, kills, hits, coins, powerups, level
   complete, etc.). Patched to write into the source modality folder
   (`eeg/`) instead of the hard-coded `func/` used by the fMRI dataset.

## Stimuli

The replay step needs the gym-retro integration files for `SuperMarioBros-Nes`
(ROM + `data.json` + initial state files). The Neuromod dataset ships them
under `stimuli/SuperMarioBros-Nes/`; copy or symlink that directory here, or
pass `--stimuli /path/to/neuromod/mario/stimuli` to `generate_replays.py`.
