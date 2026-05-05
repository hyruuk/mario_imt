# mario_imt

BIDSification and analysis pipeline for the IMT Mario EEG dataset, mirroring
the layout of the Courtois Neuromod Mario sub-dataset.

## Layout

```
.
├── code/             # Pipeline scripts (bidsify, annotations, replays)
├── sourcedata/       # Raw recordings (gitignored)
└── bids/             # BIDSified output (gitignored)
```

See `code/README.md` for the pipeline order and details.

## Setup with uv

```bash
uv sync                       # core deps (bidsify only)
uv sync --extra all           # everything: bidsify + annotations + replays
uv sync --extra annotations   # just annotations
uv sync --extra replays       # just replays (heavy: stable-retro, opencv, ...)
```

## Run the pipeline

```bash
# 1. BIDSify sourcedata/ -> bids/
uv run python code/bidsify/bidsify.py --sourcedata sourcedata --output bids

# 2. Generate replay derivatives (variables, video, lowlevel, summary)
uv run --extra replays python code/replays/generate_replays.py \
    --datapath bids --output bids --stimuli /path/to/stimuli

# 3. Generate annotated event files
uv run --extra annotations python code/annotations/generate_annotations.py \
    --datapath bids --output_path bids
```
