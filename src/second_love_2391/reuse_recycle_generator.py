from second_love_2391.settings import *
import tensorflow as tf
from collections import Counter

class ReuseRecycleDataset:
    def __init__(self, directory):
        self.directory = Path(directory)

    def get_dataset(self,
                    directory,
                    subset,
                    validation_split=None,
                    seed=SEED,
                    image_size=IMAGE_SIZE,
                    batch_size=BATCH_SIZE,
                    label_mode="int",
                    class_names=None,
                    shuffle=True,
                    labels='inferred'):
        args = locals()
        _ = args.pop('self')
        _ = args.pop('directory')
        _ = args.pop('subset')

        return tf.keras.utils.image_dataset_from_directory(
            directory=directory,
            subset=subset,
            **args)

    def get_n_samples(self, dataset, label):
        n_samples = len(dataset.file_paths)
        ds = dataset.unbatch()
        ds = ds.map(
            lambda image: (image, tf.constant(label)),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        return ds, n_samples

    def train_val_test_split(self):
        # load train set
        train_ds = self.get_dataset(
            self.directory / 'train',
            'training',
            validation_split=VAL_TRAIN_SPLIT
        )

        # load validation set
        val_ds = self.get_dataset(
            self.directory / 'train',
            'validation',
            validation_split=VAL_TRAIN_SPLIT
        )

        # load test set
        test_ds = self.get_dataset(
            self.directory / 'test',
            None,
            class_names=train_ds.class_names,
            shuffle=False
        )

        # batch processing optimization
        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(AUTOTUNE)
        val_ds = val_ds.prefetch(AUTOTUNE)
        test_ds = test_ds.prefetch(AUTOTUNE)

        return train_ds, val_ds, test_ds

    def train_val_test_balanced_split(self):
        # reuse
        reuse_train = self.get_dataset(
            self.directory / 'train/reuse/',
            subset='training',
            validation_split=VAL_TRAIN_SPLIT,
            labels=None
        )
        reuse_train, n_reuse_train = self.get_n_samples(reuse_train, 1)

        reuse_val = self.get_dataset(
            self.directory / 'train/reuse/',
            subset='validation',
            validation_split=VAL_TRAIN_SPLIT,
            labels=None
        )
        reuse_val, n_reuse_val = self.get_n_samples(reuse_val, 1)

        # recycle
        recycle_train = self.get_dataset(
            self.directory / 'train/recycle/',
            subset='training',
            validation_split=VAL_TRAIN_SPLIT,
            labels=None
        )
        recycle_train, n_recycle_train = self.get_n_samples(recycle_train, 0)

        recycle_val = self.get_dataset(
            self.directory / 'train/recycle/',
            subset='validation',
            validation_split=VAL_TRAIN_SPLIT,
            labels=None
        )
        recycle_val, n_recycle_val = self.get_n_samples(recycle_val, 0)

        n_train = min(n_reuse_train, n_recycle_train)
        n_val = min(n_reuse_val, n_recycle_val)

        train_ds = (
            reuse_train.shuffle(1000).take(n_train)
            .concatenate(
                recycle_train.shuffle(1000).take(n_train)
            )
            .shuffle(1000)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )

        val_ds = (
            reuse_val.take(n_val)
            .concatenate(
                recycle_val.take(n_val)
            )
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )

        # test
        reuse_test = self.get_dataset(
            self.directory / 'test/reuse/',
            None,
            labels=None
        )
        reuse_test, n_reuse_test = self.get_n_samples(reuse_test, 1)

        recycle_test = self.get_dataset(
            self.directory / 'test/recycle/',
            None,
            labels=None
        )
        recycle_test, n_recycle_test = self.get_n_samples(recycle_test, 0)

        n_test = min(n_reuse_test, n_recycle_test)

        test_ds = (
            reuse_test.take(n_test)
            .concatenate(
                recycle_test.take(n_test)
            )
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )

        return train_ds, val_ds, test_ds

    def get_info(self, dataset) -> dict:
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
    LOCAL_DATADIR = PROJECT_ROOT/'structured_data/clothingdatasetsecondhand'
    rr_dataset = ReuseRecycleDataset(LOCAL_DATADIR)
    train, val, test = rr_dataset.train_val_test_balanced_split()
    print(rr_dataset.get_info(train))
    print(rr_dataset.get_info(val))
    print(rr_dataset.get_info(test))
