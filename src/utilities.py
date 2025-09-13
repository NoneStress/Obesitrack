import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib as plt 

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
def encodage(df, colonnes):
    df_encoded = df.copy()
    for colonne in colonnes:
        df_encoded[colonne] = df_encoded[colonne].map({'yes':1,"no":0})
    return df_encoded

def encoder(df, colonnes):
    df_encoded = df.copy() 
    encode = OneHotEncoder(sparse_output= False, drop= None)
    encoded_array = encode.fit_transform(df[colonnes])
    encoded_col = encode.get_feature_names_out(colonnes)
    df_encoded = pd.concat([
        df_encoded.drop(columns= colonnes).reset_index(drop = True),
        pd.DataFrame(encoded_array, columns= encoded_col)
    ], axis= 1)
    return df_encoded

def label(df, colonne):
    df_encoded = df.copy()
    encoder = LabelEncoder()
    df_encoded[colonne] = encoder.fit_transform(df_encoded[colonne])
    return df_encoded , encoder