import tensorflow as tf
from second_love_2391.settings import *
from collections import Counter

TRAIN_DIR = PROJECT_ROOT / 'structured_data/clothingdatasetsecondhand/train'
TEST_DIR = PROJECT_ROOT / 'structured_data/clothingdatasetsecondhand/test'

def train_val_test_split():
    # load train set
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=VAL_TRAIN_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    # load validation set
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=VAL_TRAIN_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    # load test set
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=train_ds.class_names,
        shuffle=False
    )

    # batch processing optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds

def balance(dataset) -> dict:
    info_dict = {}
    class_counts = Counter()
    for _, labels in dataset:
        class_counts.update(labels.numpy().tolist())

    for idx, class_name in enumerate(CLASS_NAMES):
        info_dict[class_name] = class_counts[idx]

    if len(info_dict) == 2:
        c1, c2 = tuple(CLASS_NAMES)
        info_dict['ratio'] = info_dict[c1] / info_dict[c2]

    return info_dict

if __name__ == '__main__':
    train, val, test = train_val_test_split()
    print(balance(train))
    print(balance(val))
    print(balance(test))
