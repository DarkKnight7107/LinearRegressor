import numpy as np
import matplotlib.pyplot as plt

def mse(y1, y2):
    return np.mean((y1 - y2)**2, axis=0)

def huberloss(y1, y2, d = 1):
    a = np.abs(y1 - y2)

    return np.mean(np.where(a < d, a**2/2, d*(a - d/2)), axis=0)

if __name__ == "__main__":
    print("import losses")
