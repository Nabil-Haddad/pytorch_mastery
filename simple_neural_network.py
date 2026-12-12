import torch
import torch.nn as nn
import torch.nn.functional as F

# create a model class that inherites the nn.Module

class Model(nn.Module):
    # Input layer (4 features of the flower) -> 
    # Hidden layer1 (number of neurons) -> Hidden layer2 (number of neurons)
    # -> Output layer (3 classes of the flower)
    # This model topology is 1 input layer, 2 hidden layers and an output layer


    # --- In this step we are creating the layers
    def __init__(self, in_features = 4, hidden_1 = 6, hidden_2 = 8, out_classes = 3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_1) # hidden layer 1
        self.fc2 = nn.Linear(hidden_1, hidden_2)    # hidden layer 2
        self.out = nn.Linear(hidden_2, out_classes) # output layer


    # --- Now we need to create a function that do the forward pass
    def forward(self, x):
        x = self.fc1(x) # calculate layer 1 using the input
        x = F.relu(x)    # use the activation function on the putput of layer 1
        x = self.fc2(x) # calculate layer2 using the output of the activation function as an input
        x = F.relu(x)   # use the activation function on the uouput of layer 2
        x = self.out(x)
        return x


if __name__ == "__main__":

    # pick a manual seed for randominazation
    torch.manual_seed(41)

    # crate an instance of the model
    model = Model(4,6,8,3)