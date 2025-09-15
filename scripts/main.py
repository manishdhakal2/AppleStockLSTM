import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loader import get_data
from train import train_model
from evaluate import eval_model
from model import nnLSTM


if __name__ == "__main__":
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"On Device {device}")
    batch_size=64
    lr = 0.001
    epochs = 8

    #Load the data
    train_loader = get_data("train",batch_size,device )
    test_x, test_y = get_data("test", None,None)
    val_loader = get_data("val", batch_size, device)




    model = nnLSTM(1,18).to(device)


    train_model(model, train_loader, val_loader, lr, epochs)

    eval_model(model, test_x, test_y,device)







