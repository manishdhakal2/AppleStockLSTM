import numpy as np
import torch
from model import nnLSTM
import torch.nn as nn


def train_model(model:nnLSTM,train_loader,val_loader,lr,epochs):
    #Initialize optimizer and Loss function

    print("Starting the model training.....")
    #optimizer= torch.optim.SGD(params=model.parameters(),lr=lr,momentum=0.9)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn= nn.MSELoss()

    #Loop over epochs
    for epoch in range(epochs):
        current_loss=0.0
        model.train()

        #loop over batches
        for x,y in train_loader:

            #Training Loop
            y_pred=model(x)

            loss=loss_fn(y_pred.squeeze(),y)
            current_loss+=loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_loss=current_loss/len(train_loader)


        #Check validation loss
        model.eval()
        current_loss=0.0

        with torch.no_grad():
            for x,y in val_loader:
                y_pred=model(x)
                loss=loss_fn(y_pred.squeeze(),y)
                current_loss+=loss.item()



        val_loss=current_loss/len(val_loader)

        print(f"Epoch : {epoch}, TrainLoss={train_loss:.3f} ValLoss={val_loss:.3f}")

    return model
