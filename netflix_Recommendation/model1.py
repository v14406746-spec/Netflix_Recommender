from sklearn.preprocessing import MultiLabelBinarizer,MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
df =pd.read_csv("Dataset.csv")

df =df[df["type"]=="Movie"].reset_index(drop=True)

X=df[['listed_in', 'director', 'release_year']]

mlb = MultiLabelBinarizer()

data = X['listed_in'].str.split(', ')

encoded = mlb.fit_transform(data)

direct_data = X['director'].str.split(', ')
dir_encoded = mlb.fit_transform(direct_data)

minmaxscalar = MinMaxScaler()



year_encoded = minmaxscalar.fit_transform(X[['release_year']])



X_final = np.hstack(
    (
        encoded*3,
        dir_encoded,
        year_encoded*5
    )
)

model = NearestNeighbors(
    n_neighbors=6,
    metric="cosine",
    algorithm="brute"
)

model.fit(X_final)

movie_name = input("Movie Name?: ")

matches = df[df['title'].str.contains(movie_name,case=False,regex = False,na=False)]

if matches.empty:
    print("Movie not found")
else:
    index = matches.index[0]

    X_final[index:index+1]

    distance, indices = model.kneighbors(
        X_final[index:index+1]
    )
    print("Recommended: ")
    for i in indices[0]:
        if i!=index:
            print(df.iloc[i]['title'])