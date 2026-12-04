
import os
import cv2
import glob
import numpy as np
import pandas as pd

from cellpose import models
from subprocess import run

from matplotlib import pyplot as plt
import tifffile
import shutil
from augmentation import apply_clahe
from utils import cell_filter, instance2semantics, bitwise_not, apply_global_equalization
from fine_tuning import MODEL_SAVE_PATH, ROOTDIR, inference, load_checkpoint


def get_last_evaluation_file(prefix, dir):

    files = glob.glob(os.path.join(dir, f"{prefix}*.xlsx"))

    if len(files) == 0:
        raise FileNotFoundError(f"No evaluation files found: {prefix}")

    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return files[0]

def evaluate():

    bl = models.CellposeModel(gpu=True, model_type='cyto3')
    ft1 = load_checkpoint(os.path.join(MODEL_SAVE_PATH, 'models', 'ft1'))
    ft2 = load_checkpoint(os.path.join(MODEL_SAVE_PATH, 'models', 'ft2'))

    names = {
        "baseline": (bl, None),
        'clahe': (bl, apply_clahe),
        'ge': (bl, apply_global_equalization),
        'inverse': (bl, bitwise_not),
        'claheinverse': (bl, lambda x: bitwise_not(apply_clahe(x))),
        "ft1": (ft1, None),
        "ft2": (ft2, None),
        "ft3": (ft2, apply_clahe)
    }

    gt_dir = os.path.join(ROOTDIR, 'he_test_gt', 'ft')
    names_list = sorted(os.listdir(gt_dir))
    test_indexing = dict(enumerate(names_list))
    test_imgs = [tifffile.imread(os.path.join(gt_dir, n, f"{n}-img.tif")) for n in names_list]

    eval_script_path = os.path.join("src", "eval", "cell_eval_multi.py")
    gt_dir = os.path.join(ROOTDIR, 'he_test_gt', 'ft')
    pred_dir = os.path.join(ROOTDIR, 'predictions')
    eval_dir = os.path.join(ROOTDIR, 'eval_0.5')

    for name, (model, func) in names.items():
        inference(model, name, test_indexing, test_imgs, func=func, chan=[0, 0])
        # execute the script for evaluation
        run(
            ['python', \
                eval_script_path, \
                '-g', gt_dir, \
                '-d', pred_dir, \
                '-o', eval_dir,], 
                cwd=os.path.join(ROOTDIR, 'cs-benchmark'),
                check=True)


    # Plot the evaluations 
    res_dir = os.path.join(ROOTDIR, 'eval_0.5')
    runs = [
        ('Cellpose3', get_last_evaluation_file('baseline', res_dir)),
        ('CLAHE+Cellpose3', get_last_evaluation_file('clahe', res_dir)),
        ('Inv.+Cellpose3', get_last_evaluation_file('inverse', res_dir)),
        ('GE.+Cellpose3', get_last_evaluation_file('ge', res_dir)),
        ('CLAHE+Inv.+Cellpose3', get_last_evaluation_file('claheinverse', res_dir)),
        ('FT', get_last_evaluation_file('ft1', res_dir)),
        ('Aug+FT', get_last_evaluation_file('ft2', res_dir)),
        ('Aug+FT+CLAHE', get_last_evaluation_file('ft3', res_dir)),
    ]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
          '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    metrics = ['precision', 'recall', 'f1', 'PQ']

    legends = [l for l, _ in runs]
    dfs = {l: pd.read_excel(os.path.join(os.getcwd(), '..', 'eval_0.5', f)) for l, f in runs}

    table = pd.DataFrame(columns=['Methods']+metrics)

    for i, l in enumerate(legends):
        print(f"Model {i+1} ({l}):")
        table.loc[i, 'Methods'] = l
        for m in metrics:
            # print(f"  {m}: Mean={dfs[l][m].mean():.4f}, Std={dfs[l][m].std(ddof=0):.4f}")
            table.loc[i, m] = f'{dfs[l][m].mean():.2f} ± {dfs[l][m].std(ddof=0):.2f}'

    print(table)
    table.to_csv('performance_compare_0.5.csv', index=False)

    fig, axes = plt.subplots(len(metrics), 1, figsize=(5, 14), sharey=True)
    for ax, m in zip(axes, metrics):
        bp = ax.boxplot([dfs[l][m] for l in legends], tick_labels=legends, patch_artist=True)
        for box, c in zip(bp['boxes'], colors):
            box.set_facecolor(c)
            box.set_alpha(0.6)
        for med in bp['medians']:
            med.set_color('black')
        ax.set_title(f'{m} comparison (IoU > 0.5)')
        ax.tick_params(axis='x', rotation=45)
        for t in ax.get_xticklabels():
            t.set_ha('right')
    plt.tight_layout()
    plt.show()
    fig.savefig('performance_compare_boxplots_0.5.png', dpi=300, bbox_inches='tight')

        
if __name__ == "__main__":
    evaluate()




    
