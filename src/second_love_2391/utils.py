import os
from pathlib import Path
from datasets import load_dataset, load_from_disk
import warnings
import numpy as np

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
              force_download=False):
    """
    Download the specified dataset.

    Args:
        dataset_url (str, optional):
            Path to HuggingFace database. Defaults to hf_dataset_url.
        make_copy (str, optional):
            Create local copy? Defaults to 'auto' (copy to be created if it does not exist yet).
        force_download (bool, optional):
            Redownload database? Defaults to False.

    Returns:
        datasets.dataset_dict.DatasetDict: dataset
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
            dataset.save_to_disk(local_data_path)

    return dataset

def get_train_test_data():
    dataset = load_data()
    return dataset['train'], dataset['test']

def get_train_data():
    data_train, _ = get_train_test_data()
    return data_train

def get_test_data():
    _, test_data = get_train_test_data()
    return test_data


if __name__ == '__main__':
    load_data(make_copy=False)
