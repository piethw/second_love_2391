import os
from pathlib import Path
from datasets import load_dataset, load_from_disk
from datasets.dataset_dict import DatasetDict
import warnings
import numpy as np
import shutil
from datetime import datetime

hf_dataset_url = os.getenv('DATA_URL', "wargoninnovation/clothingdatasetsecondhand")
proj_root = Path(__file__).resolve().parents[2]

usage = {
    'export': 1,
    'reuse': 1,
    'recycle': 0,
    'rcycle': 0

}

def load_data(dataset_url:str=hf_dataset_url,
              make_copy='auto',
              force_download=False) -> DatasetDict:
    """
    Download dataset from the specified url.

    Args:
        dataset_url (str, optional):
            Path to HuggingFace database. Defaults to "wargoninnovation/clothingdatasetsecondhand".
        make_copy (str, optional):
            Create local copy? Defaults to 'auto' (copy to be created if it does not exist yet).
        force_download (bool, optional):
            Redownload database? Defaults to False.

    Returns:
        DatasetDict: dataset
    """
    local_data_dir = Path(proj_root) / os.getenv('DATA_DIR', 'raw_data')
    local_data_path = local_data_dir / dataset_url.split('/')[-1]
    print(local_data_path)
    local = False
    if not force_download and os.path.exists(local_data_path):
        dataset = load_from_disk(local_data_path)
        local = True
    else:
        dataset = load_dataset(dataset_url)

    if isinstance(make_copy, str) and make_copy=='auto':
        if not os.path.exists(local_data_path):
            make_copy = True
        else:
            make_copy = False

    if make_copy:
        if not local:
            if os.path.exists(local_data_path):
                warnings.warn(f'File {local_data_dir} already exists. It is going to be overwritten.')
                shutil.rmtree(local_data_path)
            dataset.save_to_disk(local_data_path)

    return dataset

def get_train_test_data() -> tuple:
    """
    Get train and test data in the form of DatasetDict.

    Returns:
        tuple: (train, test) datasets
    """
    dataset = load_data()
    return dataset['train'], dataset['test']

def get_train_data() -> DatasetDict:
    """
    Get train dataset in the form of DatasetDict.

    Returns:
        DatasetDict: train dataset
    """
    data_train, _ = get_train_test_data()
    return data_train

def get_test_data() -> DatasetDict:
    """
    Get test dataset in the form of DatasetDict.

    Returns:
        DatasetDict: test dataset.
    """
    _, test_data = get_train_test_data()
    return test_data

def time_stamp(format="%Y%m%d_%H%M%S"):
    return datetime.now().strftime(format)


if __name__ == '__main__':
    load_data(make_copy=False)
