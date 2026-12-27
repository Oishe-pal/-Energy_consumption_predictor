import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def fit_energy_model():
    df=pd.read_csv("energy_data.csv")
    features=["Building Type",
              "Square Footage",
              "Number of Occupants",
              "Appliances Used",
              "Average Temperature",
              "Day of Week"]
    target="Energy Consumption"

    df=df[features+[target]].dropna()

    X=df[features]
    Y=df[target]

    X_train,X_test,Y_train,Y_test=train_test_split(X,Y, test_size=0.2,random_state=40)

    categorical=["Building Type","Day of Week"]
    numeric=[f for f in features if f not in categorical]

    preprocess=ColumnTransformer([
        ("num",StandardScaler(),numeric),
        ("cat",OneHotEncoder(drop="first",sparse_output=False),categorical)
    ])

    model=make_pipeline(preprocess,LinearRegression())
    model.fit(X_train,Y_train)

    Y_predict=model.predict(X_test)
    metrices={
        "mse": mean_squared_error(Y_test,Y_predict),
        "r2":r2_score(Y_test,Y_predict)
    }
    return model,X,X_train,X_test,Y_train,Y_test,features,target,metrices

def get_learning_curve(model,X_train,Y_train):
    # train on 10% to 100% of the data and score each size with 5-fold cross-validation
    sizes,train_scores,val_scores=learning_curve(
        model,X_train,Y_train,
        train_sizes=np.linspace(0.1,1.0,10),
        cv=KFold(n_splits=5,shuffle=True,random_state=40),
        scoring="neg_root_mean_squared_error",
        shuffle=True,random_state=40
    )
   
    return sizes,-train_scores.mean(axis=1),-val_scores.mean(axis=1)


if __name__=="__main__":
    _, _, _, _, _, _, _, _, metrics = fit_energy_model()
    print("MSE:", metrics["mse"], "R²:", metrics["r2"])



d
