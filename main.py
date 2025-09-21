import pandas as pd

from preproccessor import Preproccessor

df = pd.read_csv('A:\Загрузки\BikeData.csv')
preproccessor = Preproccessor(df)
preproccessor.add_hours_interval_feature()
preproccessor.encode_categorical_features()
print(preproccessor.means())
print(preproccessor)
print(preproccessor.get_df().head())
print('Hello')