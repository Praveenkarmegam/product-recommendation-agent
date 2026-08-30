import pandas as pd


products = pd.read_csv("data/products.csv")


print("\nCOLUMNS:")
print(products.columns.tolist())


print("\nDATA TYPES:")
print(products.dtypes)


print("\nFIRST ROW:")
print(products.iloc[0])


print("\nRAW DATAFRAME:")
print(products.head())