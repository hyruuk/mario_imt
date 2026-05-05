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

## Event onset alignment

The PsychoPy `events.tsv` files include a `sample` column that holds an LSL
timestamp. When the matching XDF is converted, its first EEG sample's LSL
timestamp is used as `t0` and the events `onset` is rewritten as
`sample - t0`, putting events on the same clock as the EEG file. Pass
`--no-align` to keep the original PsychoPy-relative onsets.
