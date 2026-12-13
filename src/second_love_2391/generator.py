from second_love_2391.settings import *
from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import re
import matplotlib.pyplot as plt
import warnings
from copy import deepcopy
from PIL import Image
import numpy as np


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
        self.garments = {'train': {}, 'test': {}, 'val': {}}

        if os.path.exists(self.data_dir / 'val'):
            self.val_dir = self.data_dir / 'val'
            self.val_df = pd.read_csv(Path(self.val_dir) / 'meta.csv')
        else:
            self.val_dir = None
            self.val_df = None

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
        if subset == 'train':
            dir = self.train_dir
        elif subset == 'test':
            dir = self.test_dir
        elif subset == 'val':
            if self.val_dir is not None:
                dir = self.val_dir
            else:
                dir = self.train_dir
        return generator.flow_from_dataframe(
            dataframe=df,
            directory=dir,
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
                             val_df=None,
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
        if val_df is None:
            train_df, val_df = self._train_val_split(train_df,
                                                     val_train_split,
                                                     balanced)
        target = self._decode_target(train_df)

        train_dg = self.get_train_generator()
        val_dg = self.get_custom_generator()
        test_dg = self.get_custom_generator()

        train_ds = self.get_dataset(train_dg, train_df, 'train')
        val_ds = self.get_dataset(val_dg, val_df, 'val')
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

        val_df = self.val_df
        if val_df is not None:
            val_df = self.val_df[['file_path', 'usage']]
            val_df = val_df[val_df['usage'].isin(active)]
            val_df['usage'] = val_df['usage'].map(c_map)

        test_df = self.test_df[['file_path', 'usage']]
        test_df = test_df[test_df['usage'].isin(active)]
        test_df['usage'] = test_df['usage'].map(c_map)

        return self.train_val_test_split(train_df, test_df, val_df,
                                         val_train_split,
                                         balanced)

    @classmethod
    def decode_filename(cls, filename):
        match = re.match(r"^(?P<key>[^_]+)_(?P<id>.+)\.png$", filename)
        return match.group('key'), match.group('id')

    def group_by_id(self, df=None):
        if df is not None:
            garments = {}
            for _, row in df.iterrows():
                img_side, obj_id = self.decode_filename(row.filename)
                if obj_id not in garments:
                    garments[obj_id] = [img_side]
                else:
                    garments[obj_id].append(img_side)
            return garments

        # train
        self.garments['train'] = self.group_by_id(df=self.train_df)

        # test
        self.garments['test'] = self.group_by_id(df=self.test_df)

        # val
        if self.val_df is not None:
            self.garments['val'] = self.group_by_id(df=self.val_df)


    def get_garments(self, subset='all'):
        if len(self.garments['train']) == 0:
            self.group_by_id()
        if subset == 'train':
            return self.garments['train']
        if subset == 'test':
            return self.garments['test']
        if subset == 'val':
            return self.garments['val']
        if subset == 'all':
            all_g = deepcopy(self.garments['train'])
            for id, sides in self.garments['test'].items():
                if id in all_g:
                    all_g[id] += sides
                else:
                    all_g[id] = sides
            if len(self.garments['val']) > 0:
                for id, sides in self.garments['val'].items():
                    if id in all_g:
                        all_g[id] += sides
                    else:
                        all_g[id] = sides
            return all_g

    def show_examples(self, filters={}, subset='all', ids=[], num=10):
        if subset == 'train':
            df = self.train_df
        elif subset == 'test':
            df = self.test_df
        elif subset == 'val':
            df = self.val_df
        elif subset == 'all':
            df = pd.concat((self.train_df, self.val_df, self.test_df), axis=0, ignore_index=True)
        else:
            raise ValueError(f'Unhandled subset {subset}.')

        garments = self.get_garments(subset)

        for col, vals in filters.items():
            df = df[df[col].isin(vals)]
        if len(ids) == 0:
            if num < 0:
                num = len(df)
            ids = list(garments.keys())[:num]

        num = len(ids)
        cols = max([len(garments[id]) for id in ids])
        fig, axes = plt.subplots(num, cols, figsize=[10,num*5])
        for i, id in enumerate(ids):
            if id not in garments:
                warnings.warn(f'Garment with id: {id} does not exist in the {subset} dataset.')
                continue
            for j in range(cols):
                if num == 1:
                    axes[j].axis('off')
                else:
                    axes[i,j].axis('off')
            for j, key in enumerate(garments[id]):
                filename = f'{key}_{id}.png'
                rows = df[df.filename == filename]
                row = rows.iloc[0]
                image_path = self.data_dir / 'train' / row.file_path
                if not os.path.exists(image_path):
                    image_path = self.data_dir / 'test' / row.file_path
                image = plt.imread(image_path)
                if num == 1:
                    axes[j].imshow(image)
                    axes[j].set_title(f'{key}_{id} \n damImg: {row.damageimage} | dam2img: {row.damage2image} \n'
                                      f'dam3img: {row.damage3image}')
                else:
                    axes[i,j].imshow(image)
                    axes[i,j].set_title(f'{key}_{id} \n damImg: {row.damageimage} | dam2img: {row.damage2image} \n'
                                        f'dam3img: {row.damage3image}')

        plt.show()


    def garment_train_val_test_split(self, generate_db=False, db_dir='kagle_data_new/clothingdatasetsecondhand'):
        df = pd.concat((self.train_df, self.test_df), axis=0, ignore_index=True)
        df['usage'] = df.usage.str.lower()

        garments = self.get_garments('all')
        garments = {gk: gv for gk, gv in garments.items() if len(gv) == 2}
        garments_df = pd.DataFrame(index=list(garments.keys()), columns=['usage'])
        garments_usage = []
        for g_id, sides in garments.items():
            rows = df[df.filename == f'{sides[0]}_{g_id}.png']
            garments_usage.append(rows.usage.iloc[0])
        garments_df['usage'] = garments_usage
        garments_df = garments_df[garments_df.usage.isin(['reuse', 'export', 'recycle'])]

        tmp, test_set = train_test_split(
            garments_df,
            test_size=TEST_TRAIN_SPLIT,
            random_state=SEED,
            stratify=garments_df.usage)

        train_set, val_set = train_test_split(
            tmp,
            test_size=VAL_TRAIN_SPLIT,
            random_state=SEED,
            stratify=tmp.usage
        )

        if generate_db:
            train_dir = PROJECT_ROOT / db_dir / 'train'
            test_dir = PROJECT_ROOT / db_dir / 'test'
            val_dir = PROJECT_ROOT / db_dir / 'val'
            (train_dir / 'images').mkdir(parents=True, exist_ok=True)
            (test_dir / 'images').mkdir(parents=True, exist_ok=True)
            (val_dir / 'images').mkdir(parents=True, exist_ok=True)

            train_filenames = [
                f'{side}_{id}.png' for id in train_set.index for side in garments[id]
            ]
            val_filenames = [
                f'{side}_{id}.png' for id in val_set.index for side in garments[id]
            ]
            test_filenames = [
                f'{side}_{id}.png' for id in test_set.index for side in garments[id]
            ]
            train_df = df[df.filename.isin(train_filenames)]
            val_df = df[df.filename.isin(val_filenames)]
            test_df = df[df.filename.isin(test_filenames)]

            for _, row in train_df.iterrows():
                image_path = self.data_dir / 'train' / row.file_path
                if not os.path.exists(image_path):
                    image_path = self.data_dir / 'test' / row.file_path
                image = Image.open(image_path)
                image.save(train_dir / row.file_path)
            train_df.to_csv(train_dir / 'meta.csv')

            for _, row in val_df.iterrows():
                image_path = self.data_dir / 'train' / row.file_path
                if not os.path.exists(image_path):
                    image_path = self.data_dir / 'test' / row.file_path
                image = Image.open(image_path)
                image.save(val_dir / row.file_path)
            val_df.to_csv(val_dir / 'meta.csv')

            for _, row in test_df.iterrows():
                image_path = self.data_dir / 'train' / row.file_path
                if not os.path.exists(image_path):
                    image_path = self.data_dir / 'test' / row.file_path
                image = Image.open(image_path)
                image.save(test_dir / row.file_path)
            test_df.to_csv(test_dir / 'meta.csv')


        return list(train_set.index), list(val_set.index), list(test_set.index)

    def damage_filter(self, df):
        df = df[df["usage"].isin(["reuse", "recycle"])].copy()

        # Convert target to binary classification
        df["usage"] = df["usage"].map({"reuse": 1, "recycle": 0})

        # Keep all reuse garments
        reuse_mask = df["usage"] == 1

        # Decode filenames
        decoded = df.loc[~reuse_mask, "filename"].apply(self.decode_filename)

        # Extract image sides and garment IDs
        sides = decoded.str[0]

        # Identify damaged sides
        damage_cols = ["damageimage", "damage2image", "damage3image"]
        damage = df.loc[~reuse_mask, damage_cols]

        # Keep recycle samples if:
        # 1. The image side is damaged
        # 2. No damaged side is specified
        keep_recycle = (
            damage.eq(sides, axis=0).any(axis=1)
            | damage.isna().all(axis=1)
        )

        recycle_mask = df["usage"] == 0
        recycle_indices = df.index[recycle_mask][keep_recycle]

        return df.loc[reuse_mask | df.index.isin(recycle_indices)].reset_index(drop=True)


if __name__ == '__main__':
    dg = DatasetGenerator(PROJECT_ROOT / 'kaggle_data/clothingdatasetsecondhand')
    # train_ds, _, _ = dg.train_val_test_split_usage(balanced=True)
    # print(train_ds.class_indices)
    # dg.garment_train_val_test_split(generate_db=True)
    dg = DatasetGenerator(PROJECT_ROOT / 'kaggle_data_new/clothingdatasetsecondhand')
    dg.show_examples(ids=['2023_11_06_07_07_20'])
