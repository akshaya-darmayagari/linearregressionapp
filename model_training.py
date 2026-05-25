import pandas as pd
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset

housing=fetch_california_housing()

df=pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"]=housing.target

# Features and target

X=df.drop(
    "Price",
    axis=1
)

y=df["Price"]

# Split

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)

X_test=scaler.transform(X_test)

# Model

model=LinearRegression()

model.fit(
    X_train,
    y_train
)

# Save files

pickle.dump(
    model,
    open(
        "model.pkl",
        "wb"
    )
)

pickle.dump(
    scaler,
    open(
        "scaler.pkl",
        "wb"
    )
)

print("Model Saved Successfully")