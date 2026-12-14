import torch
import pandas as pd
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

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

    pd.set_option('future.no_silent_downcasting', True)

    # create a url for the data 
    url = 'https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/0e7a9b0a5d22642a06d3d5b9bcbad9890c8ee534/iris.csv'
    df = pd.read_csv(url)

    # show the data 
    print(df.head())
    print(df.info())
    print(df['species'].unique())

    # preprocessing
    df['species'] = df['species'].map({'setosa': 0, 'versicolor': 1, 'virginica': 2})


    # Seperate train set and test set 
    X = df.drop("species" , axis= 1)
    y = df["species"]

    # Since our model accepts only tensor, first we need to transform those objects into a numpy arrays
    X = X.values
    y = y.values

    print(X)
    print(y)

    # Train test split
    X_train, X_test , y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 41)

    # converst the data into tensors
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)

    """
    In PyTorch, a Long tensor (torch.int64 / torch.long) stores 64-bit whole numbers, while a Float tensor (torch.float32 / torch.float) stores 32-bit decimal numbers
    """


    # Set the loss function
    criterion = nn.CrossEntropyLoss()
    # Choose an optimazor, learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)


    # train our data 
    epochs = 100
    losses = []
    for i in range(epochs):
        # foarward pass and get a prediction
        y_pred = model.forward(X_train)
        # messure the loss
        loss = criterion(y_pred, y_train)
        # save the losses
        losses.append(loss.detach().numpy())

        if i % 10 == 0:
            print(f"epoch {i} and loss {loss}")

        # backprobagation
        optimizer.zero_grad()  # clear the old gradients
        loss.backward()        # compute new gradients (who is to blame)
        optimizer.step()       # update the weights using the gradients

    #graph it out
    plt.plot(range(epochs), losses)
    plt.xlabel('loss/error')
    plt.ylabel('Epoch')
    plt.show()


    # Evaluate the model on the test dataset
    with torch.no_grad():    # Basicaly turn off backprobagation 
        y_eval = model.forward(X_test) # Get the prediction
        loss = criterion(y_eval, y_test) # Calculate the loss
        print(loss)


    correct = 0
    with torch.no_grad():
        for i, data in enumerate(X_test):
            y_eval = model.forward(data)

            print(f"{i + 1}. {str(y_eval)}")

            # correct or not
            if y_eval.argmax().item() == y_test[i]:
                correct += 1

    print(f"we got {correct} correct out of {len(X_test)}")

    