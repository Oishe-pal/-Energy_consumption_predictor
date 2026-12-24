import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_energy_model():
    df=pd.read_csv("energy_data.csv")
    features=["Square Footage",
              "Number of Occupants",
              "Appliances Used",
              "Average Temperature"]
    target=["Energy Consumption"]

    df=df[features+[target]].dropna()

    X=df[features]
    Y=df[target]

    X_train,X_test,Y_train,Y_test=train_test_split(X,Y, test_size=0.2,random_state=42)

    model=make_pipeline(StandardScaler(),LinearRegression())
    model.fit(X_train,Y_train)

    Y_predict=model.predict(Y_test)
    metrices={
        "mse": mean_squared_error(Y_test,Y_predict),
        "r2":r2_score(Y_test,Y_train)
    }
    return model,X,X_train,X_test,Y_train,Y_test,features,target,metrices


if __name__=="__main__":
    _, _, _, _, _, _, _, _, metrics = fit_energy_model()
    print("MSE:", metrics["mse"], "R²:", metrics["r2"])



