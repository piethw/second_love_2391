import numpy as np
import pandas as pd
from second_love_2391.utils import get_train_data, get_test_data
from PIL import Image
from io import BytesIO

class DataSample():
    def __init__(self, dataset='auto', size=10, random_state=42):
        rng = np.random.default_rng(seed=random_state)

        if isinstance(dataset, str):
            if dataset == 'train':
                dataset = get_train_data()
            elif dataset == 'test':
                dataset = get_test_data()

        filtered = dataset.filter(
            lambda sample: sample['usage'] in [0, 1, 2, 6, 7, 8, 9]
        )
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

    def get_features(self, column_name):
        return {i: val for i, val in enumerate(self.dataset.features[column_name].names)}

    def get_dataframe(self):
        if self.df is None:
            self.df = self.dataset.to_pandas()
        return self.df

    def get_columns(self):
        df = self.get_dataframe()
        return list(df.columns)

    def get_usage(self, map='auto'):
        df = self.get_dataframe()
        col = df['usage']
        if map is None:
            return col
        if map == 'auto':
            return col.map(self.get_features('usage')).map(self.usage_map)

    def get_images(self):
        df = self.get_dataframe()
        X = np.array([Image.open(BytesIO(im["bytes"])) for im in df['image']])
        return X

    def get_X_y(self):
        return self.get_images(), self.get_usage()


if __name__ == '__main__':
    input = DataSample('train', size=10)
    X = input.get_images()
    print(X.shape)
