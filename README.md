# FGASF

This repository contains the source code for "A Feedback-Guided Active Sensing Framework for Perceived-Exertion Estimation Using Wearable Multimodal Signals".

## Dataset

The endpoint features and resampled signal windows were derived from the following datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- [WSD4FEDSRM](https://doi.org/10.5281/zenodo.8415066), Merve Nur Yasar, Marco Sica, Brendan O'Flynn, Salvatore Tedesco and Matteo Menolotto — `Dataset/Yasar/processed_data/`
- [SWIFTIES](https://doi.org/10.5281/zenodo.15172815), Patricia O'Sullivan — `Dataset/SWIFTIES/processed_data/`
- [Thomas/Wahlström](https://doi.org/10.5281/zenodo.17259403), james, IMU-EMG-RPE-Estimation v1.1 — `Dataset/Thomas/processed_data/`

The experiments start from these processed features and signal windows. Thomas/Wahlström has 1,003 endpoints and 737 available windows. The 266 missing windows contain NaNs.

## How to run this project

The reference runs used Windows 11 (x86-64), Python 3.11.9, CPU XGBoost 3.2.0 and PyTorch 2.14.1 with CUDA 12.6. With the same seed, XGBoost sampling produced different predictions and acquisition decisions on Linux.

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

### Step 1: Training and evaluating FGASF

`python main_fgasf.py --dataset all --jobs 3`

Nested fitting can take several days. Repeat the command to reuse compatible fits in `Results/`. Choose a new `--output_dir` for older, unmarked results or when switching platforms.

### Step 2: Running the comparison and ablation experiments

Only the MOMENT comparison requires `momentfm`. For the full evaluation, use a separate environment with the same dependencies as above. The tested installation keeps NumPy 2.4.6. `pip check` reports a conflict because `momentfm` pins NumPy 1.25.2.

```bash
python -m pip install --no-deps momentfm==0.1.4
python main_eval.py --dataset all
```

[MOMENT-1-small](https://huggingface.co/AutonLab/MOMENT-1-small/tree/411e288267f82cce86296dbe4d6c8bc533cc162f) downloads on first use. For offline runs, set `MOMENT_DIR` to a directory containing that revision's `config.json` and `model.safetensors`.

For a shorter run without MOMENT:

```bash
python main_fgasf.py --dataset Thomas --jobs 3 --output_dir Results/Thomas_only
python main_eval.py --dataset Thomas --experiment ablation --output_dir Results/Thomas_only
```

Full results go to the output directory. Partial evaluations go to `Reports/<dataset>/<experiment>/` inside it. Cross-dataset Holm adjustments require all three datasets.
