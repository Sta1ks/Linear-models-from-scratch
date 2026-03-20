import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns 
import math

class MyLinearRegression:
    def __init__(self, method='normal', learning_rate=0.01, epochs=1000):
        self.theta = None
        self.learning_rate = learning_rate
        self.method = method
        self.epochs = epochs

    
    def add_intercept(self, X): 
        intersection = np.ones((X.shape[0], 1)) #adding column of ones, intercept parameter
        return np.column_stack((intersection, X))
    
    def fit(self, X, y):

        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
 
        X = (X - self.mean) / self.std # scale features
        X = self.add_intercept(X)  # add intercept

        y = np.ravel(y)

        if self.method == "normal":
            self.fit_normal(X, y)

        elif self.method == "gd":
            self.fit_gradient_descent(X, y)

        else:
            raise ValueError("method must be 'normal' or 'gd'")
        
    def fit_normal(self, X, y):
        self.theta = np.linalg.pinv(X) @ y

    def fit_gradient_descent(self, X, y):

        m, n = X.shape
        self.theta = np.zeros(n)

        for _ in range(self.epochs):

            preds = X @ self.theta
            error = preds - y

            gradient = (1/m) * (X.T @ error)

            self.theta -= self.learning_rate * gradient
            

    def predict(self, X):

        X = (X - self.mean) / self.std
        X = self.add_intercept(X)

        return X @ self.theta

    def loss(self, y_test, y_pred):
        mse = np.mean((y_test - y_pred)**2)
        rmse = math.sqrt(mse)
        print('Mean squared error: ', mse)
        print('Root mean squared error: ', rmse)



class MyLogisticRegression():
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.theta = None
        self.learning_rate = learning_rate
        self.epochs = epochs

    def add_intercept(self, X): 
        intercept = np.ones((X.shape[0], 1))
        return np.column_stack((intercept, X))

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X_train, y_train):
        # feature scaling
        self.mean = X_train.mean(axis=0)
        self.std = X_train.std(axis=0)
        self.std[self.std == 0] = 1
        X = (X_train - self.mean) / self.std
        X = self.add_intercept(X)

        y = np.ravel(y_train)

        m, n = X.shape
        self.theta = np.zeros(n)

        for _ in range(self.epochs):
            preds = self.sigmoid(X @ self.theta)
            gradient = (1 / m) * (X.T @ (preds - y))
            self.theta -= self.learning_rate * gradient

        return self.theta

    def predict_proba(self, X):
        X = (X - self.mean) / self.std
        X = self.add_intercept(X)
        return self.sigmoid(X @ self.theta)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


