from second_love_2391.settings import *
from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

class DatasetGenerator:
    def __init__(self, directory):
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
        args = locals()
        args.pop('self')
        kwargs = args.pop('kwargs')
        args.update(kwargs)
        return ImageDataGenerator(**args)

    def get_custom_generator(self, **kwargs):
        return ImageDataGenerator(**kwargs)

    def get_dataset(self, generator, df, subset='train'):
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
        columns = list(df.columns)
        target = columns[0]
        idx = 0
        while target in ignore and  idx < len(columns):
            idx += 1
            target = columns[idx]

        return target

    def _train_val_split(self, df, val_train_split=VAL_TRAIN_SPLIT, balanced=False):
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
        active = [k[0] for k,v in usage_map.items() if v != 'drop']
        c_map = {k[0]: v for k, v in usage_map.items()}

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
    dg.train_val_test_split_usage(balanced=True)
