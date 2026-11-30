# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset

The objective is to develop a Recurrent Neural Network (RNN) model to predict stock prices using historical stock market data. The dataset contains stock information such as Open, High, Low, Close, Adjusted Close and Volume. The closing price is selected for prediction. The dataset is preprocessed using MinMaxScaler and converted into sequences of 60 time steps. The RNN model is trained using the training dataset and used to predict stock prices on the test dataset.

## DESIGN STEPS
### STEP 1: 

Import the required libraries such as NumPy, Pandas, Matplotlib, Scikit-learn and PyTorch for data processing, visualization and model development.

### STEP 2: 

Load the training and testing datasets using Pandas. Extract the closing prices and normalize the data using MinMaxScaler.

### STEP 3: 

Create sequences of 60 time steps using the closing price data. Convert the sequences into PyTorch tensors and create a DataLoader for training.

### STEP 4: 

Define the Recurrent Neural Network model using an RNN layer and a fully connected layer. Set the loss function as Mean Squared Error (MSE) and optimizer as Adam.

### STEP 5: 

Train the RNN model using the training dataset for multiple epochs. Calculate the training loss for each epoch and plot the training loss.

### STEP 6: 


Use the trained model to predict stock prices on the test dataset. Convert the predicted and actual values back to original scale and plot the comparison.


## PROGRAM

### Name: ASHRATHI S

### Register Number: 212224230025

```python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Load datasets
df_train = pd.read_csv('trainset.csv')
df_test = pd.read_csv('testset.csv')

# Use closing prices
train_prices = df_train['Close'].values.reshape(-1, 1)
test_prices = df_test['Close'].values.reshape(-1, 1)

# Normalize data
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_prices)
scaled_test = scaler.transform(test_prices)

# Create sequences
def create_sequences(data, seq_length):
    x, y = [], []
    for i in range(len(data) - seq_length):
        x.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(x), np.array(y)

seq_length = 60
x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)

# Convert to PyTorch tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# Create DataLoader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
class RNNModel(nn.Module):
    def __init__(self):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=50,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

model = RNNModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
num_epochs = 50
train_losses = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.6f}")
print('Name: ASHRATHI S')
print('Register Number: 212224230025')

plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()
model.eval()

with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Convert normalized values to actual prices
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

print('Name: ASHRATHI S')
print('Register Number: 212224230025')

plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()

print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')

```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="737" height="617" alt="image" src="https://github.com/user-attachments/assets/eaaf7527-0e38-425b-83b6-037b142be7d4" />

## True Stock Price, Predicted Stock Price vs time

<img width="1225" height="782" alt="image" src="https://github.com/user-attachments/assets/3779a163-0b6a-410f-874c-e0a6d738e125" />

### Predictions

The program prints the final predicted stock price and actual stock price from the test data.

Predicted Price: [value]

Actual Price: [value]

The exact numerical values depend on model training.

## RESULT

Thus, a Recurrent Neural Network (RNN) model was successfully developed and trained using historical stock closing price data. The model predicted stock prices on the test dataset, and the training loss and actual versus predicted stock price graphs were plotted successfully.
