import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as tt



class StockDataset(Dataset):
    def __init__(self,x,y,device):
        self.x=torch.tensor(x,dtype=torch.float32, device=device)
        self.y=torch.tensor(y,dtype=torch.float32, device=device)

    def __getitem__(self,item):
        return self.x[item],self.y[item]

    def __len__(self):

        #Return the sequence length
        return self.x.shape[0]



def get_data(dtype,batch_size,device):
    """ param dtype must be train, test or val
        Returns a tuple of numpy arrays of features and target"""
    if dtype not in ["train", "test", "val"]:
        raise ValueError("type must be 'train', 'test' or 'val'")



    data=pd.read_csv(f"../data/{dtype}.csv")

    #Every column except the last
    data_x=np.array(data.iloc[:,:-1])
    print(f"Shape of data _x of {dtype} ={data_x.shape}")

    #Target column for y
    data_y=np.array(data.iloc[:,-1])

    if dtype=="test":
        return data_x,data_y

    return get_loader(data_x ,data_y, batch_size, device)



def get_loader(np_x, np_y, batch_size, device):

    #Instantiate a dataset
    dataset_x = StockDataset(np_x, np_y, device=device)

    #Create a loader
    data_loader = DataLoader(dataset_x, shuffle=True, batch_size=batch_size, num_workers=1)
    return data_loader





