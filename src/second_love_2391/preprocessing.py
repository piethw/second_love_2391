import numpy as np
import pandas as pd
from datasets.dataset_dict import DatasetDict
from second_love_2391.utils import get_train_data, get_test_data, proj_root
from PIL import Image
from io import BytesIO
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import train_test_split
import os
import warnings

IMAGE_SIZE = (224, 224)          # (height, width)
IMAGE_SHAPE = (*IMAGE_SIZE, 3)   # what the model's Input expects


def preprocess_images(images, image_size=IMAGE_SIZE) -> np.ndarray:
    """
    Resize and normalise a list of images for the CNN.

    Args:
        images: PIL images or numpy arrays (any size), e.g. from DataSample.get_X_y().
        image_size: target (height, width).

    Returns:
        np.ndarray: shape (n, height, width, 3), values in [-0.5, 0.5].
    """
    arrays = []
    for img in images:
        if not isinstance(img, Image.Image):          # numpy array -> PIL image
            img = Image.fromarray(np.asarray(img, dtype=np.uint8))
        img = img.convert("RGB").resize((image_size[1], image_size[0]))  # PIL wants (width, height)
        arrays.append(np.asarray(img))
    X = np.stack(arrays).astype(np.float32)
    return X / 255.0 - 0.5


def preprocess_single_image(img, image_size=IMAGE_SIZE) -> np.ndarray:
    """
    Preprocess ONE image (PIL image or raw bytes) for model.predict, e.g. in the API.

    Returns:
        np.ndarray: shape (1, height, width, 3).
    """
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(BytesIO(img))
    return preprocess_images([img], image_size)

def split_train_val(X, y, val_size=0.3, random_state=42):
    """Split into train/validation sets, keeping class proportions (stratified)."""
    return train_test_split(X, y, test_size=val_size,
                            stratify=y, random_state=random_state)

class DataSample():
    """
    Class for initial data processing
    """
    def __init__(self,
                 dataset:(DatasetDict, str)='train',
                 size=10,
                 random_state=42):
        """
        Class constructor.
        Upon instantiation, filtering is applied: samples whose usage value
        is one of ['remake', 'energy recovery', 'repair'] are dropped.

        Args:
            dataset (str, optional):
                Dataset to be processed. Three different settings are possible:
                 - an instance of DatasetDict (previously downloaded)
                 - 'train' - here the HuggingFace dataset is first downloaded,
                   then the train part is extracted and used for processing
                 - 'test' - here the HuggingFace dataset is first downloaded,
                   then the test part is extracted and used for processing
            size (int, optional):
                Size of sample to be processed. Defaults to 10. When size = -1,
                then the entire dataset is processed.
            random_state (int, optional):
                Random state determining selection of sample. Defaults to 42.
                Using the same random_state value guarantees that the same
                random sample will be generated from the dataset.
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
        """
        Provide the list of possible values for the variable.

        Args:
            column_name (str):
                Name of data column.

        Returns:
            list: list of possible values.
        """
        if column_name not in self.dataset.features:
            raise ValueError(f'Unhandled column name {column_name}.')

        return {i: val for i, val in enumerate(self.dataset.features[column_name].names)}

    def get_dataframe(self) -> pd.DataFrame:
        """
        Convert dataset to pandas.DataFrame.

        Returns:
            pd.DataFrame: dataset as pd.DataFrame.
        """
        if self.df is None:
            self.df = self.dataset.to_pandas()
        return self.df

    def get_column_names(self) -> list:
        """
        Get list of dataset column names.

        Returns:
            list: Column names.
        """
        df = self.get_dataframe()
        return list(df.columns)

    def get_column(self, column_name:str, map:dict=None) -> np.ndarray:
        """
        Get values of the specified columns as np.ndarray.

        Args:
            column_name (str):
                Column name.
            map (dict, optional):
                Map values to another set. Defaults to None.

        Raises:
            ValueError: if the column name is not present in the dataset.

        Returns:
            np.ndarray: values for the specified column.
        """
        df = self.get_dataframe()
        if column_name not in self.dataset.features:
            raise ValueError(f'Unhandled column name {column_name}.')
        col = df[column_name]
        if map is not None:
            col = col.map(map)
        return col.array

    def get_usage(self, map='auto') -> np.ndarray:
        """
        Get the 'usage' column with mapped values:
         - reuse/export -> 1
         - recycle      -> 0

        Args:
            map (dict, str, optional):
                Map for the values. Defaults to 'auto'.

        Returns:
            np.ndarray: Values of the 'usage' column.
        """
        df = self.get_dataframe()
        col = df['usage']
        if map is None:
            return col
        if map == 'auto':
            return col.map(self.get_possible_values('usage')).map(self.usage_map)

    def get_images(self) -> np.ndarray:
        """
        Get sample images as numpy ndarray of the shape [n, m, p, c], where:
         - n: sample size
         - m: resolution in first dimension
         - p: resolution in second dimension
         - c: number of channels (typically 3: RGB)

        Returns:
            np.ndarray: images in the form described above.
        """
        df = self.get_dataframe()
        X = np.array([Image.open(BytesIO(im["bytes"])) for im in df['image']])
        return X

    def get_X_y(self, mode='image|usage'):
        """
        Get initially preprocessed data in the form (X, y) for
        the supervised learning, where:
         - X: input features
         - y: usage outcome

        Args:
            mode (str, optional):
            Modelling mode. Defaults to 'image|usage'.

        Returns:
            tuple: X, y
        """
        if mode == 'image|usage':
            return self.get_images(), self.get_usage()
        raise ValueError(f'Unhandled mode {mode}')

    def structured_data(self,
                               root_dir='structured_data',
                               mode='image|usage') -> None:
        """"
        Create structured data to train and test CNN models.
        It forms the following structure:
          - root_dir:
            - train
              - reuse
              - recycle
            - test
              - reuse
              - recycle

        Args:
        root_dir (str, Path)
                        Root directory of structured data.
            mode (str, optional):
                    Modelling mode. Defaults to 'image|usage'.

        Returns:
            None
        """
        if mode != 'image|usage':
            raise ValueError(f'Unhandled mode {mode}.')

        def reuse_recycle(usage):
            if usage in [0, 1, 6, 8]:
                return 'reuse'
            else:
                return 'recycle'
        def time_stamp():
            return datetime.now().strftime("%Y%m%d_%H%M%S")

        data_dir = proj_root / root_dir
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
        DataSample('train', size=size).structured_data(root_dir)
        DataSample('test', size=int(size*test_train_ratio)).structured_data(root_dir)


if __name__ == '__main__':
    # input = DataSample('train', size=-1)
    # input.create_structured_data('structured_data')
    DataSample.create_structured_data('work_data', size=100)
