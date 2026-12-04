import os 
import sys
import glob
import shutil
import cv2
import random
import tifffile
import numpy as np
import utils

from cellpose import models, train
from matplotlib import pyplot as plt
from augmentation import apply_clahe, augment_image

SEED = 42
random.seed(SEED)

def load(folder):
    img_idx = os.path.basename(folder) 
    img = tifffile.imread(os.path.join(folder, f"{img_idx}-img.tif"))
    mask = tifffile.imread(os.path.join(folder, f"{img_idx}-instancemask.tif"))
    return img, mask

ROOTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL_SAVE_PATH = os.path.join(ROOTDIR, "checkpoints")
DATA_PATH = os.path.join(ROOTDIR, "CellBinDB")

SUBSET = "HE"

def split_dataset(ratios=[0.7, 0.85, 1]):
    folder = sorted(glob.glob(os.path.join(DATA_PATH, SUBSET, "*")))
    random.shuffle(folder)

    N = len(folder)
    train_set = folder[:int(N*ratios[0])]
    val_set = folder[int(N*ratios[0]):int(N*(ratios[1]))]
    test_set = folder[int(N*(ratios[1])):]
    test_indexing = {i: os.path.basename(f) for i, f in enumerate(test_set)}
    train_imgs, train_masks = zip(*[load(f) for f in train_set])
    val_imgs, val_masks = zip(*[load(f) for f in val_set])
    test_imgs, test_masks = zip(*[load(f) for f in test_set])
    print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
    return train_set, val_set, test_set, \
        train_imgs, train_masks, val_imgs, val_masks, test_imgs, test_masks, \
            test_indexing

def save_loss(train_loss, val_loss, save_dir='../', filename='loss_plot.png'):
    save_path = os.path.join(save_dir, filename)
    plt.figure(figsize=(5, 3))
    plt.plot(train_loss, label='Train Loss', marker='^')
    plt.plot(val_loss, label='Validation Loss', marker='s')
    plt.title('Losses over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.yticks(np.arange(0, max(max(train_loss), max(val_loss)) + 0.1, 0.3))
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path)
    plt.close()

def train_(model, train_imgs, train_masks, val_imgs, val_masks, model_name, \
          chan=[0, 0], n_epochs=10, weight_decay=0.01, batch_size=8):
    model_path, train_loss, val_loss = train.train_seg(
        model.net,
        train_data=list(train_imgs), train_labels=list(train_masks),
        test_data=list(val_imgs), test_labels=list(val_masks),
        channels=chan,
        n_epochs=n_epochs,
        weight_decay=weight_decay,
        batch_size=batch_size,
        save_path=os.path.join(MODEL_SAVE_PATH),
        model_name=f"{model_name}"
    )
    save_loss(train_loss, val_loss, save_dir=MODEL_SAVE_PATH, filename=f'{model_name}.png')
    return model_path

def load_augmented_data(train_set, test_indexing, aug_data_dir='./CellBinDB/aug_HE'):

    mixing_ratio = 0.5
    aug_data_dir = os.path.join(ROOTDIR, aug_data_dir)
    os.makedirs(aug_data_dir, exist_ok=True)
    if not os.listdir(aug_data_dir):
        print("Augmented data directory is empty. Augmenting data...")
        for folder in glob.glob(os.path.join(ROOTDIR, DATA_PATH, SUBSET, "*")):
            augment_image(folder, aug_data_dir)
            
    blur_train_set = sorted(glob.glob(os.path.join(aug_data_dir, "*")))
    blur_train_set = [f for f in blur_train_set if os.path.basename(f) not in test_indexing.values()]
    # sample a subset of augmented data to mix with the original training set
    sampled_aug_set = random.sample(blur_train_set, int(len(blur_train_set) * mixing_ratio))
    aug_train_set = train_set + sampled_aug_set
    aug_imgs, aug_masks = zip(*[load(f) for f in aug_train_set])
    ratios = 0.80
    aug_train_imgs = aug_imgs[:int(len(aug_imgs)*ratios)]
    aug_train_masks = aug_masks[:int(len(aug_masks)*ratios)]
    aug_val_imgs = aug_imgs[int(len(aug_imgs)*ratios):]
    aug_val_masks = aug_masks[int(len(aug_masks)*ratios):]
    return aug_train_imgs, aug_train_masks, aug_val_imgs, aug_val_masks

def fetch_test_data(src_dir, dst_dir, test_indexing):
    
    for i, img_index in test_indexing.items():
        img_path = os.path.join(src_dir, img_index, f"{img_index}-img.tif")
        mask_path = os.path.join(src_dir, img_index, f"{img_index}-mask.tif")
        instance_mask_path = os.path.join(src_dir, img_index, f"{img_index}-instancemask.tif")
        img_dst = os.path.join(dst_dir, img_index, f"{img_index}-img.tif")
        mask_dst = os.path.join(dst_dir, img_index, f"{img_index}-mask.tif")
        instance_mask_dst = os.path.join(dst_dir, img_index, f"{img_index}-instancemask.tif")
        os.makedirs(os.path.dirname(img_dst), exist_ok=True)
        os.makedirs(os.path.dirname(mask_dst), exist_ok=True)
        os.makedirs(os.path.dirname(instance_mask_dst), exist_ok=True)
        shutil.copy2(img_path, img_dst)
        shutil.copy2(mask_path, mask_dst)
        shutil.copy2(instance_mask_path, instance_mask_dst)


def inference(model, model_name, test_indexing, test_imgs, \
             func=None, prediction_dir='./predictions', chan=[0, 0]):
    # Check if evaluate folder include the test images and masks
    test_gt_dir = os.path.join(ROOTDIR, 'he_test_gt', 'ft')
    os.makedirs(test_gt_dir, exist_ok=True)
    if len(os.listdir(test_gt_dir)) != len(test_indexing):
        src_dir = os.path.join(ROOTDIR, DATA_PATH, SUBSET)
        fetch_test_data(src_dir=src_dir, dst_dir=test_gt_dir, test_indexing=test_indexing)

    for i, img in enumerate(test_imgs):
        if func is not None:
            img = func(img)
        masks, flows, styles = model.eval(img, diameter=None, channels=chan)
        semantics = utils.instance2semantics(masks)
        semantics[semantics > 0] = 255
        indexing = test_indexing[i]
        filename = indexing + "-img.tif"
        save_dir = os.path.join(prediction_dir, model_name, indexing)
        os.makedirs(save_dir, exist_ok=True)
        tifffile.imwrite(os.path.join(save_dir, filename), semantics, compression='zlib')

def load_checkpoint(model_path):
    return models.CellposeModel(gpu=True, pretrained_model=str(model_path))

def fine_tune():
    model= models.CellposeModel(gpu=True, model_type='cyto3')
    chan = [0, 0]

    train_set, val_set, test_set, \
    train_imgs, train_masks, val_imgs, val_masks, test_imgs, test_masks, test_indexing = split_dataset()
    # FT model
    path1 = train_(model, train_imgs, train_masks, val_imgs, val_masks, model_name='ft1')
    # FT with augmentation
    model = models.CellposeModel(gpu=True, model_type='cyto3')
    aug_train_imgs, aug_train_masks, aug_val_imgs, aug_val_masks = load_augmented_data(train_set=train_set, test_indexing=test_indexing)
    path2 = train_(model, aug_train_imgs, aug_train_masks, aug_val_imgs, aug_val_masks, model_name='ft2')

    # evaluate the model on the test set
    model1 = load_checkpoint(path1)
    model2 = load_checkpoint(path2)

    inference(model1, 'ft1', test_indexing, test_imgs)
    # inference(model2, 'ft2', test_indexing, test_imgs)


if __name__ == "__main__":
    fine_tune()