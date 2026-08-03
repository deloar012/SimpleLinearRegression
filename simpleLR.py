class SimpleLR:
    def __init__(self):
        self.b=None
        self.m=None
        pass
    # y=mx+b,, b=y^ -mx^
    def fit(self,X_train,y_train):
        num=0
        den=0
        # m=((xi-x^) (yi-y^))   /    (xi-x^)^2
        for i in range (X_train.shape[0]):
            num+=(X_train.iloc[i]-X_train.mean())*(y_train.iloc[i]-y_train.mean())
            den+=(X_train.iloc[i]-X_train.mean())*(X_train.iloc[i]-X_train.mean())
        self.m=num/den
        self.b=y_train.mean()-(self.m*X_train.mean())
        print(f"M means Slop {self.m}")
        print(f"B means Intercept {self.b}")
    def predict(self,X_test):
        # y=mx+b
        return self.m*X_test+self.b


import numpy as np
import pandas as pd
df=pd.read_csv("clean_data.csv")
df=df.select_dtypes(include="number")
df=df.drop(columns="Unnamed: 0")
print(df.shape)
# print(df.sample(2))
X = df["Votes"]
y = df["Aggregate rating"]
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
slr=SimpleLR()
slr.fit(X_train,y_train)
print("Prediction:", slr.predict(X_test.iloc[0]))
print("X value:", X_test.iloc[0])
print("Actual y:", y_test.iloc[0])