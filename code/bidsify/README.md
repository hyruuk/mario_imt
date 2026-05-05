# Mario EEG BIDSification

Converts the contents of `sourcedata/` into a BIDS-EEG dataset under `bids/`,
mirroring the layout of the Courtois Neuromod Mario sub-dataset.

## Source layout (input)

```
sourcedata/
  sub-01/                     # PsychoPy task_stimuli output
    ses-001/
      sub-01_ses-001_<TS>.log
      sub-01_ses-001_<TS>_SuperMarioBros-Nes_LevelX-Y_NNN.bk2
      sub-01_ses-001_<TS>_task-mario_run-NN_events.tsv
  sub-P001/                   # LSL recorder output
    ses-S001/
      eeg/
        sub-P001_ses-S001_task-Default_run-NNN_eeg.xdf
```

`SUBJECT_MAP` and `SESSION_MAP` at the top of `bidsify.py` map the two
recorder-side IDs onto the same BIDS subject/session. Update them when more
participants are added.

## Output layout

```
bids/
  dataset_description.json
  participants.tsv / participants.json
  task-mario_eeg.json
  README
  sub-01/ses-001/
    eeg/
      sub-01_ses-001_task-mario_run-01_eeg.{vhdr,vmrk,eeg}
      sub-01_ses-001_task-mario_run-01_eeg.json
      sub-01_ses-001_task-mario_run-01_channels.tsv
      sub-01_ses-001_task-mario_run-01_events.tsv
      ...
    gamelogs/
      sub-01_ses-001_task-mario_level-w1l1_rep-000.bk2
      ...
```

## Install & run

```
python -m venv env
source env/bin/activate
pip install -r code/bidsify/requirements.txt

python code/bidsify/bidsify.py --sourcedata sourcedata --output bids
```

## events.tsv -- LSL is the ground truth

The EEG file (and its LSL Markers stream) are the time-base ground truth.
`events.tsv` is built from the markers, all on the EEG file's clock:

| trial_type     | source                                               |
|----------------|------------------------------------------------------|
| `gym-retro_game` | one per `code 2`; `stim_file`, `level`, `duration` looked up from the matching PsychoPy `events.tsv` row (matched by rep order) |
| `fixation_cross` | one per short consecutive run of `code 3` markers (~2 s each); `duration` = first→last marker in the run |
| `frame`          | one per remaining trigger (per-frame ticks during gameplay, plus end-of-experiment bursts) |

All raw triggers are also stored on the FIF as `raw.annotations`, so an
MNE workflow can read them via `mne.io.read_raw_fif(path).annotations`.

Trigger-code constants live near the top of `bidsify.py`
(`GYM_CODE`, `FIX_CODE`, `FIX_MAX_DURATION`); update them if the PsychoPy
side changes.

`desc-annotated_events.tsv` (produced by `code/annotations/`) is built from
this `events.tsv`: it passes through the `gym-retro_game` and
`fixation_cross` rows and adds per-frame derived events (button presses,
scenes, kills, …) at onsets relative to each `gym-retro_game` start.
