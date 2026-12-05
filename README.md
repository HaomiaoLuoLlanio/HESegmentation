# HESegmentation


## Overview
This project is for ECE Computer Vision, Fall 2026. 
Our pipeline uses a fine-tuned the Cellpose3 and apply CLAHE on the images before Cellpose3 inference the segmentations.
The project also evaluates the Cellpose3 on H&E images, with and without preprocessing or fine-tuning.

| Method| Definition |
|---|---|
|baseline|The pretrained Cellpose3|
|preprocessing + Cellpose3|Images are processed with an image-processing technique (e.g., CLAHE, global equalization, etc), before Cellpose3 inference|
|Fine-tuned Cellpose3|Cellpose3 fine-tuned on a subset of H&E images|
|Fine-tuned Cellpose3 + CLAHE|Fine-tuned Cellpose3, with CLAHE applied to enhances the contrast at inference|

## Requirements

Clone the branch:
```bash
git clone https://github.com/HaomiaoLuoLlanio/HESegmentation.git
cd HESegmentation
```

Developed with Python 3.9 and macOS. Please set up the environment:
```bash
conda create --name cellseg python=3.9.18
conda activate cellseg
pip install -r requirements.txt
```

## Usage
To reproduce the results, please follow the procedures:


- Download CellBinDB and merge HE subsets with:
```bash
curl -L -o CellBinDB.zip "https://zenodo.org/records/14312044/files/CellBinDB.zip?download=1"
unzip -q CellBinDB.zip
cp -R CellBinDB/10*Genomics_HE/. CellBinDB/HE/
```

- Create a folder to save checkpoints:
```bash
mkdir checkpoints
```

- Fine-tune (FT) the Cellpose3 model:
```bash
python src/fine_tuning.py
```

- Produce the evaluation:
```bash
mkdir predictions
python src/evaluation.py
```

## Results
After these steps, you should get a figure similar to the one below:

<p align="center">
  <img src="./performance_compare_boxplots_0.5.png" alt="main_result" width="40%">
  <br>
  <em>Figure 1: Benchmarking of preprocessing-based and FT-based methods</em>
</p>


## Data mad Models
- **CellBinDB**: https://doi.org/10.5281/zenodo.14312044
- **Cellpose 3**: Cellpose3: one-click image restoration for improved cellular segmentation

## Acknowledgements
The evaluation code `cs-benchmark/src/eval/cell_eval_multi.py` for accuracy and PQ score is adapted from an [open-source project](https://github.com/STOmics/cs-benchmark). 

## Ethics and limitations
Our work is intended for project use and has not been validated with clinical data. Missed cells, incorrect boundaries, and merged instances could lead to counting cells by mistake. Additionally, our FT model is used for segmenting H&E-stained images; the model is limited to generalizing the images stained differently. Before deployment, we would obtain the representative datasets for practical tasks and scenarios. The pipeline would be evaluated on the dataset to guide the practical usages.
