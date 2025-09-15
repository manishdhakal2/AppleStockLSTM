import numpy as np
import torch
from model import nnLSTM
import pickle
import torch.nn as nn

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def export_model(model):
    torch.save(model.state_dict(), r"../data/model_weights.pth")



def eval_model(model: nnLSTM, data_x:np.ndarray,data_y:np.ndarray, device):
    """Expects a numpy array of data_x and data_y : test features and test labels
    """

    print("Training Completed: Running Evaluation Scripts.....\n")

    scaler_x = load_scaler(r"../data/scaler_x.pkl")
    scaler_y = load_scaler(r"../data/scaler_y.pkl")

    data_y = scaler_y.inverse_transform(np.expand_dims(data_y,axis=1))

    tensor_x= torch.tensor(data_x,dtype=torch.float32, device=device)

    y_pred = scaler_y.inverse_transform(model(tensor_x).detach().numpy())

    r2 = r2_score(data_y, y_pred)
    mae = mean_absolute_error(data_y, y_pred)
    mse= mean_squared_error(data_y, y_pred)

    metrics=f"MSE : {mse}\n MAE : {mae} \nR_Squared:{r2}"

    print(metrics)


    response = input(f"\n Export Model (y/n) ? : ")

    if response in ["y","Y"]:
        export_model(model)
        with open("../data/metrics.txt","w") as f:
            f.write(response)


def load_scaler(path):
    with open(path,"rb+") as f:
        scaler = pickle.load(f)

    return scaler




