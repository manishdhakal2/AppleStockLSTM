


# AppleStockLSTM

A basic project that aims to predict the **closing stock prices of Apple** using an LSTM network.

---

## 🔍 Table of Contents

- [Overview](#overview)  
- [Features](#features)  
- [Project Structure](#project-structure)  
- [Installation](#installation)  
- [Usage](#usage)  
- [Configuration](#configuration)  
- [Results](#results)  
- [Future Work](#future-work)  
- [License](#license)  

---

## Overview

This project builds and trains a Long Short-Term Memory (LSTM) neural network to predict Apple’s stock **Close** price, using historical data. It handles:

- Data loading & preprocessing  
- Scaling features & targets  
- Model training & validation  
- Saving/loading model and scalers  
- Test time evaluation & performance metrics  

---

## Features

- Univariate LSTM model (using only the closing price)  
- Configurable sequence length, hidden size, number of layers  
- Metrics: MSE, MAE, R²  
- Saving model weights + scalers for later reuse  
- Support for plotting predictions vs true values  

---

## Project Structure

```

AppleStockLSTM/
├── data/                     # Raw / processed CSV data files
├── notebooks/                # Jupyter notebooks (exploration / visualization)
├── scripts/                  # Main training, evaluation scripts
│   ├── main.py               # Main running file
│   ├── model.py              # LSTM model definition
│   ├── train.py              # Training loop
│   ├── evaluate.py           # Evaluation & metrics
│   ├── loader.py             # Data loading and dataloader creation
├── LICENSE                   # MIT License
├── requirements.txt          # requirements
└── README.md                 # Project overview & usage

````

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/manishdhakal2/AppleStockLSTM.git
   cd AppleStockLSTM
    ```

2. (Optional) Create a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate   # on Linux / macOS
   venv\Scripts\activate      # on Windows
   ```

3. Install dependencies (example with pip):

   ```bash
   pip install -r requirements.txt
   ```

   Or manually install key packages:

   ```bash
   pip install numpy pandas matplotlib torch scikit-learn
   ```

---

## Usage

### Training and evaluation


```bash
python scripts/main.py 
```

This will load saved scalers, model weights, run inference, compute metrics (MSE, MAE, R²), and optionally save the predictions.

---

## Configuration

| Parameter         | Description                               | Example Default |
| ----------------- | ----------------------------------------- |-----------------|
| `input_size`      | Number of features per time step          | `1`             |
| `hidden_size`     | Dimensionality of LSTM hidden state       | 18              |
| `num_layers`      | Number of stacked LSTM layers             | `2`             |
| `batch_first`     | Input shape format (batch, seq, features) | `True`          |
| `learning_rate`   | Learning rate for optimizer               | `0.001`         |
| `sequence_length` | How many past time steps used in input    | e.g. `20`       |

---

## Results

| Metric | Value |
| ------ | -- |
| MSE    | *42.383* |
| MAE    | *4.6206* |
| R²     | *0.991* |

Graphs are available in `notebooks/visualize_outputs.py.ipynb` showing predictions vs actual values with line plots and residuals.

---

## Future Work

* Expand to **multivariate prediction** (using multiple features like volume, open, high, low).
* Add **dropout**, regularization, and better hyperparameter tuning.
* Explore different model architectures (GRU, Transformer).
* Visualize errors/residuals over time to detect bias.

---

## License

[MIT License](LICENSE)

---

*Created by Manish Dhakal — feel free to contribute, open issues, or use this as a base for your own experiments.*





