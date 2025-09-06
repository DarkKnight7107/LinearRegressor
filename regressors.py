import numpy as np
import matplotlib.pyplot as plt


class LinearRegressor:
    def __init__(self, loss_fn, learning_rate = 0.001, n_iterations = 10000, epsilon = 0.01):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.epsilon = epsilon
        self.loss_fn = loss_fn
        self.model_parameters = None

    def fit(self, X, y):
        delta = 0.00001
        
        num_parameters = X.shape[1] + 1

        self.model_parameters = np.random.rand(num_parameters)
        gradients = np.zeros(num_parameters)
        eps = np.zeros_like(gradients) + self.epsilon
        X_ = np.insert(X,X.shape[1],np.ones(X.shape[0]), axis=1)
        delI = delta*np.identity(num_parameters)

        for i in range(self.n_iterations):
            params = np.zeros_like(delI) + self.model_parameters
            grads = delI + self.model_parameters
            gradients = (self.loss_fn(X_@grads.T, y) - self.loss_fn(X_@params.T, y))/delta
            self.model_parameters -= self.learning_rate*gradients
            # print(self.loss_fn(np.dot(X_,params.T), y))
            if (np.abs(gradients) < eps).all(0):
                break
            
    def predict(self, X):
        X_ = np.insert(X,X.shape[1],np.ones(X.shape[0]), axis=1)
        
        return (X_@self.model_parameters).reshape(-1,1)

    def __repr__(self):
        return f"Model Parameters: {self.model_parameters}"
    
if __name__ == "__main__":
    print("import regressors")
