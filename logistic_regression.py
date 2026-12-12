import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

class MyLogisticRegression():
    def __init__(self, lr = .01, n_inters = 1000):
        ## Learning Rate (alpha)
        self.lr = lr
        ## number of loops
        self.n_inters = n_inters
        ## blank weight
        self.weight = None
        
    def sig_predict(self, X):
        return sigmoid(X @ self.weight)
    
    def predict(self, X):
        return np.where((X @ self.weight) >= .5, 1, 0)
        
    def fit(self, X, y):
            
        X_rows, X_features = X.shape
            
        ## Create random weights
        self.weight = np.random.rand(X_features, 1)
            
        m = X_rows
                
        for i in range(self.n_inters):
            ## gradient 
            dw = (1/m) * (X.T) @ (self.sig_predict(X) - y)
                
            ## adjust weights
            self.weight = self.weight - self.lr * dw
            
            
def sigmoid(x):
    return np.divide(1, 1 + np.exp(-x))         

def main():
    ## init X data
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    X = X.reshape(-1, 1)
    
    ## init bias
    bias = np.ones((10, 1))
    X = np.hstack((X, bias))
    
    ## init y (answers)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    y = y.reshape(-1, 1)
    
    ## split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = .2, random_state = 42)
    
    ## --------------------- My Model -----------
    myModel = MyLogisticRegression()
    
    myModel.fit(X_train, y_train)
    
    print(myModel.predict(X_test))
    
    print(y_test)
    
    ## ------------------- SKLearn -----------------
    
    skModel = LogisticRegression()
    
    skModel.fit(X_train, y_train)
    
    print(skModel.predict(X_test))
    
main()