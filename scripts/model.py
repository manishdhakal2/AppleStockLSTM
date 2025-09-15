import numpy as np
import torch
import torch.nn as nn

class nnLSTM(nn.Module):
    def __init__(self,input_size,hidden_size):
        super(nnLSTM,self).__init__()
        self.input_size=input_size
        self.hidden_size = hidden_size
        self.num_layers=2
        self.lstm = nn.LSTM(input_size,hidden_size,num_layers=self.num_layers, batch_first=True)
        self.fc=nn.Linear(hidden_size,1)

    def forward(self,x):
        x = x.unsqueeze(2)

        #get the batch size
        batch_size=x.shape[0]

        #Initialize hidden and cell states
        h0 = torch.zeros([self.num_layers,batch_size,self.hidden_size],device=x.device)
        c0 = torch.zeros([self.num_layers,batch_size,self.hidden_size],device=x.device)

        #Get the LSTM output
        out, (h0,c0) = self.lstm(x,(h0,c0))

        #Fully connected layer output
        out = self.fc( out[:,-1,:] )

        return out