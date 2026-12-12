import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def ReLU(x):
    return (x > 0) * x
        

def ReLUderiv(x):
    return (x > 0)

class NeuralNetwork():
    def __init__(self, hiddenLayer1 = 3, hiddenLayer2 = 3, alpha = .01, n_inters = 1000):
        ## Learning Rate (alpha)
        self.alpha = alpha
        ## number of loops
        self.n_inters = n_inters            
        ## blank weight                
        self.weight_1 = None
        self.weight_2 = None
        self.weight_3 = None
        ## set value in hidden layer
        self.hiddenLayer1 = hiddenLayer1
        self.hiddenLayer2 = hiddenLayer2
    
    def fit(self, X, Y):
            
        X_rows, X_features  = X.shape 
            
        self.weight_1 = np.random.rand(X_features, self.hiddenLayer1)
        
        self.weight_2 = np.random.rand(self.hiddenLayer1, self.hiddenLayer2)
        
        self.weight_3 = np.random.rand(self.hiddenLayer2, 1)
        
        for i in range(self.n_inters):
            error = 0
                
            for j in range(len(X)):
                ## solve
                layer_0 = X[j:j+1]
                layer_1 = ReLU(np.dot(layer_0, self.weight_1))
                layer_2 = ReLU(np.dot(layer_1, self.weight_2))
                layer_3 = np.dot(layer_2, self.weight_3)
                    
                ## Calc error
                delta_3 = layer_3 - Y[j:j+1]
                delta_2 = (delta_3 @ self.weight_3.T) * ReLUderiv(layer_2)
                delta_1 = (delta_2 @ self.weight_2.T) * ReLUderiv(layer_1)
                    
                ## Calc new weight
                self.weight_1 = self.weight_1 - self.alpha * (layer_0.T @ delta_1)
                self.weight_2 = self.weight_2 - self.alpha * (layer_1.T @ delta_2)
                self.weight_3 = self.weight_3 - self.alpha * (layer_2.T @ delta_3)
                    
                error += np.sum(delta_3**2)
        
            if i % 10 == 0:
                print(error)


def main():
    df = pd.read_csv("./Dataset/winequality-total.csv", sep=";")
    
    X = df.drop(columns=["quality"]).values
    
    Y = df["quality"].values.reshape(-1, 1)
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = .2, random_state = 42)
    
    scaler = StandardScaler()
    
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.fit_transform(X_test)
    
    
    # X = np.array([[1, 0, 1],
    #           [0, 1, 1],
    #           [0, 0, 1],
    #           [1, 1, 1] ])
    
    # Y = np.array([[1], [1], [0], [0]])
    
    alpha = .1
    hiddenLayer1 = 100
    hiddenLayer2 = 50
    
    model = NeuralNetwork(hiddenLayer1, hiddenLayer2, alpha, 100)
    
    model.fit(X_train, Y_train)     
            
    
main()