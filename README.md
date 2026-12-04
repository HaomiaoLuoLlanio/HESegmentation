# HESegmentation


## Overview
This project is for ECE Computer Vision, Fall 2026. 

## Requirements
Developped with python 3.9 and macOS. Please setup the environment:
```bash
conda create --name cellseg python=3.9.18
conda activate cellseg
pip install -r requirements.txt
```

## Usage
To use the repo, please follow the procedure:

- Download CellBinDB and merge HE subsets with:
```bash
curl -L -o CellBinDB.zip "https://zenodo.org/records/14312044/files/CellBinDB.zip?download=1"
unzip -q CellBinDB.zip
cp -R CellBinDB/10*Genomics_HE/. CellBinDB/HE/
```

- Add a folder to save checkpoints
```bash
mkdir checkpoints
```

- Fine-tune (FT) the Cellpose3 model
```bash
python src/fine_tuning.py
```

- Produce the evaluation
```bash
mkdir predictions
python src/evaluation.py
```

## Results
After all steps, a figure should be produced similar to below:

<p align="center">
  <img src="./performance_compare_boxplots_0.5.png" alt="main_result" width="40%">
  <br>
  <em>Figure 1: Benchmarking of preprocessing-based and FT-based methods</em>
</p>

## Acknowledgements
The evaluation code `cs-benchmark/src/eval/cell_eval_multi.py` for accuracy and PQ score is adapted from a [open-source project](https://github.com/STOmics/cs-benchmark). 

## Data mad models
- **CellBinDB**: https://doi.org/10.5281/zenodo.14312044
- **Cellpose 3**: Cellpose3: one-click image restoration for improved cellular segmentation