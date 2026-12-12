import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

class MyLinearRegression():
    def __init__(self, lr = .01, n_inters = 1000):
        ## Learning Rate (alpha)
        self.lr = lr
        ## number of loops
        self.n_inters = n_inters
        ## blank weight
        self.weight = None
        
    def predict(self, X):
        return X @ self.weight
    
    def fit(self, X, y):
        
        X_rows, X_features = X.shape
        
        ## Create random weights
        self.weight = np.random.rand(X_features, 1)
        
        m = X_rows
            
        for i in range(self.n_inters):
            ## gradient 
            dw = (1/m) * (X.T) @ (self.predict(X) - y)
            
            ## adjust weights
            self.weight = self.weight - self.lr * dw
        
def main():
    ## init X data
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    X = X.reshape(-1, 1)
    
    ## init bias
    bias = np.ones((10, 1))
    X = np.hstack((X, bias))
    
    ## init y (answers)
    y = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    y = y.reshape(-1, 1)
    
    ## split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = .2, random_state = 42)
    
    ## -------------------------------------- My model -------------
    ## create linear regression model
    model = MyLinearRegression()
    
    ## fit model
    model.fit(X_train, y_train)
    
    ## test model
    prediction = model.predict(X_test)
    
    print("My linear regression")
    print(prediction)
    print(y_test)
    
    ## ---------------------------------- SKlearn model -------------
    
    skmodle = LinearRegression()
    
    skmodle.fit(X_train, y_train)
    
    prediction = skmodle.predict(X_test)
    
    print("SKlearn linear regression")
    print(prediction)
    print(y_test)
    

main()