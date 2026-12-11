import numpy as np
import pandas as pd
import datasets
from datasets.dataset_dict import DatasetDict
from second_love_2391.utils import get_train_data, get_test_data
from second_love_2391.settings import *
from PIL import Image
from io import BytesIO
from datetime import datetime
from pathlib import Path
import os
import warnings


def preprocess_images(images, image_size=IMAGE_SIZE, scale=False) -> np.ndarray:
    """
    Resize and normalise a list of images for the CNN.

    Args:
        images: list of PIL images (any size).
        image_size: target (height, width).
        scale: should the image be scaled (normalised)? True -> yes, False -> no.

    Returns:
        np.ndarray: shape (n, height, width, 3), values in [-0.5, 0.5].
    """
    arrays = [
        np.asarray(
            img.convert("RGB").resize((image_size[1], image_size[0]))
        )  # PIL wants (width, height)
        for img in images
    ]
    X = np.stack(arrays).astype(np.uint8)
    if scale:
        return X.astype(np.float32) / 255.0 - 0.5
    return X


def preprocess_single_image(img, image_size=IMAGE_SIZE, scale=False) -> np.ndarray:
    """
    Preprocess ONE image (PIL image or raw bytes) for model.predict, e.g. in the API.

    Returns:
        np.ndarray: shape (1, height, width, 3).
    """
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(BytesIO(img))
    return preprocess_images([img], image_size, scale)


class DataSample():
    """
    Represent and preprocess a sample from the clothing dataset.

    The class accepts either a Hugging Face ``DatasetDict`` or a dataset
    split identifier (``"train"`` or ``"test"``). During initialization,
    it filters the dataset to retain selected usage categories and can
    optionally select a reproducible random subset.

    Attributes
    ----------
    dataset_id : str
        Split identifier when a string is supplied; otherwise an empty string.
    dataset : datasets.Dataset
        Filtered dataset, optionally reduced to the requested sample size.
    df : pandas.DataFrame or None
        Cached pandas representation of the dataset.
    usage_map : dict
        Mapping from usage descriptions to binary reuse/recycle labels.
    """

    def __init__(self,
                 dataset:(DatasetDict, str)='train',
                 size=10,
                 random_state=42):
        """Load, filter, and optionally subsample a dataset.

        Parameters
        ----------
        dataset : datasets.DatasetDict or {"train", "test"}, default="train"
            Dataset source. A split name triggers loading through the
            corresponding ``get_train_data`` or ``get_test_data`` function.
            A supplied DatasetDict is used directly.
        size : int, default=10
            Number of samples to select after filtering. A negative value
            selects the entire filtered dataset.
        random_state : int, default=42
            Seed used for reproducible random sample selection.

        Notes
        -----
        Samples are filtered to retain usage identifiers
        ``[0, 1, 2, 6, 7, 8, 9]`` before subsampling.
        """

        if isinstance(dataset, str):
            self.dataset_id = dataset
            if dataset == 'train':
                dataset = get_train_data()
            elif dataset == 'test':
                dataset = get_test_data()
        else:
            self.dataset_id = ''

        filtered = dataset.filter(
            lambda sample: sample['usage'] in [0, 1, 2, 6, 7, 8, 9]
        )
        if size < 0:
            self.dataset = filtered
        else:
            rng = np.random.default_rng(seed=random_state)
            indices = rng.choice(
                        len(filtered),
                        size=size,
                        replace=False
                     )
            self.dataset = filtered.select(indices)

        self.df = None

        self.usage_map = {
            'Export': 1,
            'Reuse': 1,
            'Recycle': 0,
            'Energy recovery': 0,
            'Remake': 0,
            'Repair': 0,
            'export': 1,
            'recycle': 0,
            'reuse': 1,
            'Rcycle': 0
        }

    def get_possible_values(self, column_name:str) -> list:
        """Return the label-index mapping for a dataset feature.

        Parameters
        ----------
        column_name : str
            Name of the feature whose possible values should be retrieved.

        Returns
        -------
        dict
            Mapping from integer class indices to their corresponding labels.

        Raises
        ------
        ValueError
            If ``column_name`` is not a feature of the dataset.
        """
        if column_name not in self.dataset.features:
            raise ValueError(f'Unhandled column name {column_name}.')

        return {i: val for i, val in enumerate(self.dataset.features[column_name].names)}

    def get_dataframe(self) -> pd.DataFrame:
        """Return the dataset as a pandas DataFrame.

        The converted DataFrame is cached in ``self.df`` so subsequent calls
        reuse the same object rather than converting the dataset again.

        Returns
        -------
        pandas.DataFrame
            Tabular representation of the filtered dataset.
        """
        if self.df is None:
            self.df = self.dataset.to_pandas()
        return self.df

    def get_column_names(self) -> list:
        """Get the names of all columns in the dataset.

        Returns
        -------
        list of str
            Column names in their original order.
        """
        df = self.get_dataframe()
        return list(df.columns)

    def get_column(self, column_name:str, map:dict=None) -> np.ndarray:
        """Return a dataset column, optionally mapping its values.

        Parameters
        ----------
        column_name : str
            Name of the column to retrieve.
        map : dict, optional
            Mapping applied to the column values before returning them.

        Returns
        -------
        numpy.ndarray
            Column values as an array-like object.

        Raises
        ------
        ValueError
            If ``column_name`` is not present in the dataset features.
        """
        df = self.get_dataframe()
        if column_name not in self.dataset.features:
            raise ValueError(f'Unhandled column name {column_name}.')
        col = df[column_name]
        if map is not None:
            col = col.map(map)
        return col.array

    def get_usage(self, map='auto') -> np.ndarray:
        """Return usage labels, optionally mapped to binary targets.

        Parameters
        ----------
        map : dict or {"auto"} or None, default="auto"
            Mapping to apply. ``"auto"`` converts the dataset's integer usage
            identifiers to their names and then maps those names to binary
            labels. ``None`` returns the original usage column without mapping.

        Returns
        -------
        array-like
            Usage values. With the automatic mapping, reuse/export categories
            map to 1 and recycling-related categories map to 0.
        """
        df = self.get_dataframe()
        col = df['usage']
        if map is None:
            return col
        if map == 'auto':
            return col.map(self.get_possible_values('usage')).map(self.usage_map)

    def get_images(self) -> np.ndarray:
        """Decode the dataset images into a NumPy array.

        Returns
        -------
        numpy.ndarray
            Array of decoded images. The expected layout is
            ``(n_samples, height, width, channels)`` when all images have
            compatible dimensions.

        Notes
        -----
        Images are read from the byte payload stored in the ``image`` column.
        This method loads all selected images into memory.
        """
        df = self.get_dataframe()
        X = np.array([Image.open(BytesIO(im["bytes"])) for im in df['image']])
        return X

    def get_X_y(self, mode='image|usage'):
        """Return input features and target labels for supervised learning.

        Parameters
        ----------
        mode : str, default="image|usage"
            Modelling mode. Currently, only ``"image|usage"`` is supported.

        Returns
        -------
        tuple
            Pair ``(X, y)``, where ``X`` contains decoded images and ``y``
            contains mapped usage labels.

        Raises
        ------
        ValueError
            If the requested modelling mode is not supported.
        """
        if mode == 'image|usage':
            return self.get_images(), self.get_usage()
        raise ValueError(f'Unhandled mode {mode}')

    def structured_data(self,
                        root_dir='structured_data',
                        mode='image|usage') -> None:
        """Export images into class-specific folders.

        Creates a directory for the current dataset split and saves each image
        under either the ``reuse`` or ``recycle`` subdirectory.

        Parameters
        ----------
        root_dir : str or pathlib.Path, default="structured_data"
            Root directory under ``PROJECT_ROOT`` where the split directory
            will be created.
        mode : str, default="image|usage"
            Export mode. Currently, only ``"image|usage"`` is supported.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the mode is unsupported or the destination split directory
            already exists.
        """
        if mode != 'image|usage':
            raise ValueError(f'Unhandled mode {mode}.')

        def reuse_recycle(usage):
            if usage in [0, 1, 6, 8]:
                return 'reuse'
            else:
                return 'recycle'

        data_dir = PROJECT_ROOT / root_dir
        if os.path.exists(data_dir / self.dataset_id):
            raise ValueError(f'Directory {data_dir} already exists.'
                             'Please set a valid directory path.')

        data_dir /= self.dataset_id
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir/'reuse').mkdir()
        (data_dir/'recycle').mkdir()

        for sample in self.dataset:
            usage = reuse_recycle(sample['usage'])
            img = sample['image']
            file_path = data_dir / usage / sample['filename']
            img.save(file_path)

    @classmethod
    def create_structured_data(_,
                               root_dir='structured_data/clothingdatasetsecondhand',
                               size=-1,
                               test_train_ratio=0.3):
        """Create the folder-based train and test image datasets.

        Instantiates ``DataSample`` for the training and test splits and
        exports each split using :meth:`structured_data`.

        Parameters
        ----------
        root_dir : str or pathlib.Path, default="structured_data/clothingdatasetsecondhand"
            Root output directory, relative to ``PROJECT_ROOT``.
        size : int, default=-1
            Number of training samples to process. A negative value selects
            the complete filtered training dataset. The test sample count is
            calculated from ``size * test_train_ratio``.
        test_train_ratio : float, default=0.3
            Factor used to determine the number of test samples relative to
            the requested training sample count.

        Returns
        -------
        None
        """
        DataSample('train', size=size).structured_data(root_dir)
        DataSample('test', size=int(size*test_train_ratio)).structured_data(root_dir)

    def kaggle_data(self,
                    root_dir='kaggle_database'):
        """Export the selected split as images plus a metadata CSV.

        Images are saved in an ``images`` subdirectory. The image column is
        removed from the metadata, and a relative image path is added as
        ``file_path`` before writing ``meta.csv``.

        Parameters
        ----------
        root_dir : str or pathlib.Path, default="kaggle_database"
            Root output directory under ``PROJECT_ROOT``.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the destination directory for this dataset split already exists.
        """
        data_dir = PROJECT_ROOT / root_dir
        if os.path.exists(data_dir / self.dataset_id):
            raise ValueError(f'Directory {data_dir} already exists.'
                                'Please set a valid directory path.')

        data_dir /= self.dataset_id
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir/'images').mkdir()

        file_paths = []
        for idx, sample in enumerate(self.dataset):
            img = sample['image']
            rel_path = f'images/{Path(sample['filename']).stem}__{idx}.jpeg'
            file_path = data_dir / rel_path
            file_paths.append(rel_path)
            img.save(file_path)

        df = self.dataset.remove_columns(['image']).to_pandas()

        for col in df.columns:
            if isinstance(self.dataset.features[col], datasets.features.features.ClassLabel):
                df[col] = df[col].map({i: cls for i, cls in enumerate(self.dataset.features[col].names)})

        df['file_path'] = file_paths
        df.to_csv(f'{data_dir}/meta.csv')

    @classmethod
    def create_kaggle_data(_,
                           root_dir='kaggle_data/clothingdatasetsecondhand',
                           size=-1,
                           test_train_ratio=0.3):
        """Create Kaggle-ready image and metadata exports for both splits.

        Calls :meth:`kaggle_data` for the training and test datasets.

        Parameters
        ----------
        root_dir : str or pathlib.Path, default="kaggle_data/clothingdatasetsecondhand"
            Root output directory under ``PROJECT_ROOT``.
        size : int, default=-1
            Number of training samples to process. A negative value selects
            the complete filtered training dataset. The test sample count is
            calculated from ``size * test_train_ratio``.
        test_train_ratio : float, default=0.3
            Factor used to determine the number of test samples relative to
            the requested training sample count.

        Returns
        -------
        None
        """
        DataSample('train', size=size).kaggle_data(root_dir)
        DataSample('test', size=int(size*test_train_ratio)).kaggle_data(root_dir)


if __name__ == '__main__':
    input = DataSample('train', size=10)
    DataSample('test', -1).kaggle_data('kaggle_data/clothingdatasetsecondhand')
