#importing the libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

#Creating Linear regression class
class Linear_regression():
  def __init__(self,learning_rate,epoch):
    self.learning_rate = learning_rate
    self.epoch = epoch
  #fitting the model
  def fit(self,X,Y):
    self.m,self.n= X.shape
    print(f'M: {self.m}  N: {self.n}')
    self.X = X
    self.Y = Y
    self.w = np.zeros(self.n)
    self.b = 0
    #training the model
    for i in range(self.epoch):
      self.update_weight()
  #updating the weights and bais
  def update_weight(self):
    pred = self.predict(self.X)
    dw = -(2*(self.X.T).dot(self.Y - pred))/self.m
    db = - 2* np.sum(self.Y-pred)/self.m
    self.w = self.w - self.learning_rate*dw
    self.b = self.b - self.learning_rate*db
  #predicting the y values
  def predict(self,X):
    return X.dot(self.w)+self.b
  
#Generating some random data for testing
X = np.array([
    [2.0],
    [3.4],
    [4.2],
    [3.1],
    [4.2],
    [3.5],
    [4.5],
    [5.3],
    [2.4],
    [3.4],
    [4.3],
    [3.2],
    [5.2],
    [4.2],
    [3.1],
    [4.2],
    [3.5],
    [4.5],
    [5.3],
    [2.4],
    [3.4],
    [4.3],
    [3.2],
    [5.2],
    [2.0],
    [3.4],
    [4.2],
    [3.1],
    [4.2],
    [3.5],
    [4.5],
    [5.3],
    [2.4],
    [3.4],[4.3],[3.2],[5.2],[4.2],[3.1],[4.2],[3.5],[4.5],[5.3],[2.4],[3.4],[4.3],[3.2],[5.2],
])
Y = np.array([3.0,4.0,1.0,4.0,5.4,4.0,5.0,6.4,3.0,4.12,5.4,4.43,6.2,5.2,4.1,5.4,4.0,5.0,6.4,3.0,4.12,5.4,4.43,6.2,3.0,4.0,1.0,4.0,5.4,4.0,5.0,6.4,3.0,4.12,5.4,4.43,6.2,5.2,4.1,5.4,4.0,5.0,6.4,3.0,4.12,5.4,4.43,6.2])
print(F'SHAPE OF X{X.shape}  SHAPE OF Y: {Y.shape}')

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,train_size=0.7,random_state=2)
X_train.shape,X_test.shape,Y_train.shape,Y_test.shape
#Training the model
model = Linear_regression(learning_rate=0.01,epoch=40)
model.fit(X_train,Y_train)

print(f"weight: {model.w}")
print(f"baise: {model.b}")
#Predicting the test data
test_data_pred = model.predict(X_test)
test_data_pred
#Visualizing the test data vs predicted data
plt.scatter(X_test,Y_test,color='red')
plt.plot(X_test,test_data_pred,color='blue')
plt.show()

#Calculating MSE and MAE
def mse(real_Y_value,Y_pred):
  error=real_Y_value-Y_pred
  mse = np.mean(error**2)
  return mse
print(f'MSE is : {mse(Y_test,test_data_pred)}')


def mae(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))
print(f'MAE is : {mae(Y_test,test_data_pred)}')