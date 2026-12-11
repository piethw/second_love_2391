from second_love_2391.settings import *
from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

class DatasetGenerator:
    """
    Generates TensorFlow image datasets from image files and metadata.

    The class loads training and test metadata from CSV files, provides
    configurable image generators, and prepares training, validation,
    and test datasets.

    It also supports stratified train-validation splitting, optional
    class balancing, and mapping usage categories to binary labels.

    Parameters
    ----------
    directory : str or pathlib.Path
        Root directory containing the training and test datasets.
        Expected directory structure:

        directory/
        ├── train/
        │   ├── images/
        │   └── meta.csv
        └── test/
            ├── images/
            └── meta.csv

    Attributes
    ----------
    data_dir : pathlib.Path
        Root directory of the dataset.
    train_dir : pathlib.Path
        Directory containing training data.
    test_dir : pathlib.Path
        Directory containing test data.
    train_df : pandas.DataFrame
        Metadata associated with the training dataset.
    test_df : pandas.DataFrame
        Metadata associated with the test dataset.
    """

    def __init__(self, directory):
        """
        Initialize the dataset generator and load metadata.

        Parameters
        ----------
        directory : str or pathlib.Path
            Root directory containing the train and test subdirectories.
            Each subdirectory must contain a ``meta.csv`` file.
        """

        self.data_dir = Path(directory)
        self.train_dir = self.data_dir / 'train'
        self.test_dir = self.data_dir / 'test'
        self.train_df = pd.read_csv(Path(self.train_dir) / 'meta.csv')
        self.test_df = pd.read_csv(Path(self.test_dir) / 'meta.csv')

    def get_train_generator(
        self,
        rescale=1.,
        rotation_range=15,
        horizontal_flip=True,
        zoom_range=0.1,
        **kwargs
    ):
        """
        Create an ImageDataGenerator configured for training.

        Parameters
        ----------
        rescale : float, default=1.0
            Scaling factor applied to image pixel values.
        rotation_range : float, default=15
            Maximum rotation angle in degrees.
        horizontal_flip : bool, default=True
            Whether to randomly apply horizontal flipping.
        zoom_range : float, default=0.1
            Range for random image zoom augmentation.
        **kwargs
            Additional arguments passed to ImageDataGenerator.
            These override the corresponding default arguments.

        Returns
        -------
        tensorflow.keras.preprocessing.image.ImageDataGenerator
            Configured image generator with preprocessing and
            data augmentation options.
        """

        args = locals()
        args.pop('self')
        kwargs = args.pop('kwargs')
        args.update(kwargs)
        return ImageDataGenerator(**args)

    def get_custom_generator(self, **kwargs):
        """
        Create a custom ImageDataGenerator.

        Parameters
        ----------
        **kwargs
            Arbitrary keyword arguments passed to ImageDataGenerator.

        Returns
        -------
        tensorflow.keras.preprocessing.image.ImageDataGenerator
            Configured image generator.
        """
        return ImageDataGenerator(**kwargs)

    def get_dataset(self, generator, df, subset='train'):
        """
        Create an image dataset from a metadata DataFrame.

        The target column is determined automatically by excluding
        the columns specified in the target decoding logic.

        The dataset is generated using flow_from_dataframe and
        configured according to the selected subset.

        Parameters
        ----------
        generator : ImageDataGenerator
            Image generator used for preprocessing and augmentation.
        df : pandas.DataFrame
            Metadata containing image paths and target labels.
        subset : {'train', 'val', 'test'}, default='train'
            Dataset subset determining the image directory and
            whether samples are shuffled.

        Returns
        -------
        DirectoryIterator
            Iterator yielding batches of images and their labels.
            Binary classification is used for two target classes;
            categorical classification is used otherwise.
        """
        target = self._decode_target(df)
        return generator.flow_from_dataframe(
            dataframe=df,
            directory=self.train_dir if subset in ['train', 'val'] else self.test_dir,
            x_col='file_path',
            y_col=target,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary' if df[target].nunique()==2 else 'categorical',
            shuffle=True if subset=='train' else False,
            seed=SEED
        )

    def _decode_target(self, df, ignore=['file_path']):
        """
        Identify the target column in a metadata DataFrame.

        Selects the first column whose name is not included in the
        ignore list.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame containing image metadata and target labels.
        ignore : list of str, default=['file_path']
            Column names to exclude when searching for the target.

        Returns
        -------
        str
            Name of the selected target column.
        """
        columns = list(df.columns)
        target = columns[0]
        idx = 0
        while target in ignore and  idx < len(columns):
            idx += 1
            target = columns[idx]

        return target

    def _train_val_split(self, df, val_train_split=VAL_TRAIN_SPLIT, balanced=False):
        """
        Split training data into training and validation subsets.

        Uses stratified sampling to preserve class proportions.
        Optionally balances both subsets by randomly undersampling
        each class to match the size of the minority class.

        Parameters
        ----------
        df : pandas.DataFrame
            Input metadata DataFrame.
        val_train_split : float, default=VAL_TRAIN_SPLIT
            Proportion of samples assigned to the validation subset.
        balanced : bool, default=False
            Whether to balance the training and validation subsets
            independently using random undersampling.

        Returns
        -------
        tuple of pandas.DataFrame
            A tuple containing:
            - train_df: Training metadata.
            - val_df: Validation metadata.
        """
        target = self._decode_target(df)
        train_df, val_df = train_test_split(
            df,
            test_size=val_train_split,
            stratify=df[target],
            random_state=SEED
        )
        if balanced:
            min_samples = train_df[target].value_counts().min()
            train_df = (
                train_df
                .groupby(target, group_keys=False)
                .apply(
                    lambda x: x.sample(
                        n=min_samples,
                        random_state=SEED
                    )
                )
                .reset_index(drop=True)
            )

            min_samples = val_df[target].value_counts().min()
            val_df = (
                val_df
                .groupby(target, group_keys=False)
                .apply(
                    lambda x: x.sample(
                        n=min_samples,
                        random_state=SEED
                    )
                )
                .reset_index(drop=True)
            )

        return train_df, val_df

    def train_val_test_split(self,
                             train_df,
                             test_df,
                             val_train_split=VAL_TRAIN_SPLIT,
                             balanced=False):
        """
        Prepare training, validation, and test datasets.

        The training metadata is split into training and validation
        subsets. Separate image generators are created for each
        subset, and the corresponding TensorFlow-compatible
        iterators are returned.

        Parameters
        ----------
        train_df : pandas.DataFrame
            Metadata used for training and validation.
        test_df : pandas.DataFrame
            Metadata used for testing.
        val_train_split : float, default=VAL_TRAIN_SPLIT
            Proportion of training samples assigned to validation.
        balanced : bool, default=False
            Whether to balance the training and validation subsets
            through random undersampling.

        Returns
        -------
        tuple
            A tuple containing:
            - train_ds: Training image iterator.
            - val_ds: Validation image iterator.
            - test_ds: Test image iterator.
        """
        train_df, val_df = self._train_val_split(train_df,
                                                 val_train_split,
                                                 balanced)
        target = self._decode_target(train_df)

        train_dg = self.get_train_generator()
        val_dg = self.get_custom_generator()
        test_dg = self.get_custom_generator()

        train_ds = self.get_dataset(train_dg, train_df, 'train')
        val_ds = self.get_dataset(val_dg, val_df, 'train')
        test_ds = self.get_dataset(test_dg, test_df, 'test')

        return train_ds, val_ds, test_ds

    def train_val_test_split_usage(self,
                                   usage_map:(dict, str)='auto',
                                   val_train_split:float=VAL_TRAIN_SPLIT,
                                   balanced:bool=False):
        """
        Prepare datasets for garment reuse and recycling classification.

        Filters the original metadata according to the provided usage
        mapping, removes excluded categories, and maps the remaining
        categories to their corresponding classification labels.

        If ``usage_map='auto'``, a predefined mapping is used to
        classify supported usage categories as 'reuse' or 'recycle'.

        Parameters
        ----------
        usage_map : dict or str, default='auto'
            Mapping between original usage identifiers and their
            target labels.

            Dictionary keys are tuples containing the original usage
            identifier and its description. Values specify the
            resulting target label or 'drop' for excluded categories.

        val_train_split : float, default=VAL_TRAIN_SPLIT
            Proportion of training samples assigned to validation.
        balanced : bool, default=False
            Whether to balance the training and validation subsets
            through random undersampling.

        Returns
        -------
        tuple
            A tuple containing:
            - train_ds: Training image iterator.
            - val_ds: Validation image iterator.
            - test_ds: Test image iterator.
        """
        if isinstance(usage_map, str) and usage_map == 'auto':
            usage_map = {
                (0, 'Export'): 'drop',
                (1, 'Reuse'): 'reuse',
                (2, 'Recycle'): 'recycle',
                (3, 'Energy recovery'): 'drop',
                (4, 'Remake'): 'drop',
                (5, 'Repair'): 'drop',
                (6, 'export'): 'drop',
                (7, 'recycle'): 'recycle',
                (8, 'reuse'): 'reuse',
                (9, 'Rcycle'): 'recycle'
            }
        active = [k[1] for k,v in usage_map.items() if v != 'drop']
        c_map = {k[1]: v for k, v in usage_map.items()}

        train_df = self.train_df[['file_path', 'usage']]
        train_df = train_df[train_df['usage'].isin(active)]
        train_df['usage'] = train_df['usage'].map(c_map)

        test_df = self.test_df[['file_path', 'usage']]
        test_df = test_df[test_df['usage'].isin(active)]
        test_df['usage'] = test_df['usage'].map(c_map)

        return self.train_val_test_split(train_df, test_df,
                                         val_train_split,
                                         balanced)

if __name__ == '__main__':
    dg = DatasetGenerator(PROJECT_ROOT / 'kaggle_data/clothingdatasetsecondhand')
    train_ds, _, _ = dg.train_val_test_split_usage(balanced=True)
    print(train_ds.class_indices)
