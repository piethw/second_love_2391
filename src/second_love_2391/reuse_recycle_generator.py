from second_love_2391.settings import *
import tensorflow as tf
from collections import Counter

class ReuseRecycleDataset:
    """
    Build TensorFlow image datasets for reuse-versus-recycle classification.

    The class reads images from a directory structure and creates training,
    validation, and test datasets. It supports both the standard directory
    loader and a balanced workflow that undersamples the two classes to the
    same number of examples.

    Parameters
    ----------
    directory : str or pathlib.Path
        Root directory containing the ``train`` and ``test`` subdirectories.
        For the balanced workflow, each split is expected to contain separate
        ``reuse`` and ``recycle`` directories.

    Attributes
    ----------
    directory : pathlib.Path
        Root directory of the image dataset.
    """

    def __init__(self, directory):
        """
        Initialise the dataset helper.

        Parameters
        ----------
        directory : str or pathlib.Path
            Root directory containing the training and test image folders.
        """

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
        """
        Load an image dataset from a directory.

        This method wraps ``tf.keras.utils.image_dataset_from_directory`` and
        forwards its configuration arguments. The ``directory`` and ``subset``
        parameters are supplied separately; all remaining local arguments are
        passed to the TensorFlow loader.

        Parameters
        ----------
        directory : str or pathlib.Path
            Directory containing images, optionally organised in class folders.
        subset : {'training', 'validation', None}
            Dataset subset to load. ``'training'`` and ``'validation'`` are used
            with ``validation_split``; ``None`` loads the complete directory.
        validation_split : float or None, default=None
            Fraction of images reserved for validation.
        seed : int, default=SEED
            Random seed used for shuffling and splitting.
        image_size : tuple of int, default=IMAGE_SIZE
            Target image dimensions as ``(height, width)``.
        batch_size : int, default=BATCH_SIZE
            Number of images per batch.
        label_mode : str or None, default='int'
            Format of labels returned by the loader.
        class_names : list of str or None, default=None
            Explicit class names and their label order. If ``None``, names are
            inferred from subdirectory names when labels are inferred.
        shuffle : bool, default=True
            Whether to shuffle the images.
        labels : {'inferred', None} or array-like, default='inferred'
            Label source. Use ``None`` when loading images from a single-class
            directory and assigning labels separately.

        Returns
        -------
        tf.data.Dataset
            Dataset yielding batches of images and, when labels are enabled,
            their corresponding labels. The returned dataset also exposes
            metadata such as ``file_paths`` and ``class_names``.
        """

        args = locals()
        _ = args.pop('self')
        _ = args.pop('directory')
        _ = args.pop('subset')

        return tf.keras.utils.image_dataset_from_directory(
            directory=directory,
            subset=subset,
            **args)

    def get_n_samples(self, dataset, label):
        """
        Assign a constant class label to every image in a dataset.

        The input dataset is unbatched, mapped so that each image is paired
        with the supplied label, and returned without batching. The number of
        source images is obtained from the dataset's ``file_paths`` metadata.

        Parameters
        ----------
        dataset : tf.data.Dataset
            Image dataset created by ``get_dataset`` with ``labels=None``.
        label : int
            Integer class label to assign to every image.

        Returns
        -------
        tuple of (tf.data.Dataset, int)
            The unbatched dataset yielding ``(image, label)`` pairs and the
            number of images in the original dataset.
        """

        n_samples = len(dataset.file_paths)
        ds = dataset.unbatch()
        ds = ds.map(
            lambda image: (image, tf.constant(label)),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        return ds, n_samples

    def train_val_test_split(self):
        """
        Create the standard training, validation, and test datasets.

        The training directory is split into training and validation subsets
        using ``VAL_TRAIN_SPLIT``. The test directory is loaded separately,
        using the class-name ordering inferred from the training directory.
        All three datasets are prefetched using ``tf.data.AUTOTUNE``.

        Returns
        -------
        tuple of tf.data.Dataset
            ``(train_ds, val_ds, test_ds)`` containing batched image-label
            pairs. Class distribution is not explicitly balanced.
        """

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
        """
        Create balanced training, validation, and test datasets.

        Reuse and recycle images are loaded separately from their respective
        class directories. Each image dataset is assigned its class label
        (reuse = 1, recycle = 0). For each split, the number of examples drawn
        from each class is limited to the size of the smaller class, producing
        equal class counts. The resulting datasets are batched and prefetched.

        Training examples are shuffled before undersampling and the combined
        training dataset is shuffled again. Validation and test examples are
        not shuffled.

        Returns
        -------
        tuple of tf.data.Dataset
            ``(train_ds, val_ds, test_ds)`` containing balanced batches of
            ``(image, label)`` pairs.
        """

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
        """
        Count the number of examples belonging to each configured class.

        Iterates over the dataset and counts the integer labels in its batches.
        The resulting dictionary uses the class names defined by ``CLASS_NAMES``.
        If exactly two classes are configured, it also includes their count
        ratio, calculated as the count of the first class divided by the count
        of the second class.

        Parameters
        ----------
        dataset : tf.data.Dataset
            Dataset yielding batches of ``(images, labels)``.

        Returns
        -------
        dict
            Mapping from each class name to its sample count. For a two-class
            configuration, the dictionary additionally contains ``'ratio'``.
        """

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
