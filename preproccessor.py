import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class Preproccessor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.num_features = [col for col in df.columns if df[col].dtype != 'object']
        self.cat_features = [col for col in df.columns if col not in self.num_features]

    def means(self):
        return self.df[self.num_features].mean()

    def add_hours_interval_feature(self):
        self.df['hours_interval'] = self.df['Hour'].apply(lambda x: 0 if 0 <= x <= 8 else 1)
        self.num_features = [col for col in self.df.columns if self.df[col].dtype != 'object' and col != 'Hour']
        self.cat_features = [col for col in self.df.columns if col not in self.num_features]

    def fill_nans_values(self):
        for feat in self.num_features:
            self.df[feat] = self.df[feat].fillna(self.df[feat].median())

    def del_corr_features(self, threshold=0.8):
        corr_matrix = self.df.corr().abs()
        corr_features = []
        for n1 in range(len(corr_matrix.columns)):
            for n2 in range(n1):
                if (corr_matrix.iloc[n1, n2] > threshold) & (corr_matrix.iloc[n1, n2] != 1):
                    corr_features.append(n1)
                    self.df.drop(columns=corr_features, inplace=True)

    def drop_low_var_features(self,threshold):
        vars = self.df[self.num_features].var()
        drop_features = vars[vars<threshold].index.tolist()
        self.df.drop(columns=drop_features, inplace=True)

    def encode_categorical_features(self):
        for col in self.cat_features:
            if len(self.df[col].unique()) <= 5:
                self.df = pd.get_dummies(self.df, columns=[col])
            else:
                encode_col = self.df.groupby(col)['Temperature'].mean()
                self.df[col] = self.df[col].apply(lambda x: encode_col.loc[x])

    def get_df(self):
        return self.df

    def build_heatmap(self):
        corr_matrix = self.df.corr().abs()
        plt.imshow(corr_matrix)
        plt.colorbar()
        plt.title("Heatmap corr")
        plt.show()
        plt.savefig('heatmap_corr.png')

    def __str__(self):
        return str(self.df.head(7))


