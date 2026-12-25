# Power Plant Energy Output Prediction (PyTorch ANN Regression)

End-to-end PyTorch regression pipeline predicting net hourly electrical energy output (`PE`, in MW) from four ambient and turbine variables (`AT`, `V`, `AP`, `RH`) on `powerplant_data.csv` (9,568 rows, 0 missing values), paired with an interactive Streamlit app for single-point and batch CSV forecasting.

## 1. Problem Formulation & Dataset Architecture
- **Source data:** `powerplant_data.csv` containing `9,568` complete rows (`0` missing values, `41` exact duplicates).
- **Input features (`X`):**
  - `AT` — Ambient Temperature (°C)
  - `V` — Exhaust Vacuum (cm Hg)
  - `AP` — Ambient Pressure (mbar)
  - `RH` — Relative Humidity (%)
- **Target (`y`):** `PE` — Net hourly electrical energy output (MW).
- **Preprocessing:** `80/20` train/test split (`7,654` train / `1,914` test, `random_state=42`). `StandardScaler` is fit exclusively on `X_train` and saved to `scaler_X.joblib` to prevent data leakage during evaluation and inference.

## 2. Model Architecture & Training Pipeline
- **Framework:** PyTorch (`nn.Module`, `DataLoader`, `TensorDataset`, CPU build)
- **Architecture (`PowerPlantANN`):** `4 -> 64 (ReLU) -> 32 (ReLU) -> 1` (no final activation for continuous regression)
- **Loss & optimizer:** `nn.MSELoss()` with `Adam` (`lr=1e-3`, batch size `32`, `100` epochs)
- **Checkpointing:** Validation MSE is monitored each epoch under `model.eval()` and `torch.no_grad()`, saving the lowest-loss weights to `best_model.pt` (`best val MSE: 16.212`).

## 3. Evaluation Results

| Metric | Value |
| :--- | :---: |
| **Train MSE** | `17.2965` |
| **Test MSE** | `16.2180` |
| **Test MAE** | `3.1451 MW` |
| **Test RMSE** | `4.0272 MW` |
| **Test $R^2$ Score** | `0.9433` |

*Balanced train and test MSE indicate good generalization without overfitting.*

## 4. Repository Structure & Quickstart

```text
powerplant-ann-regression/
├── .streamlit/
│   └── config.toml                    # Light theme UI configuration
├── .gitignore                         # Ignored cache/checkpoint files
├── app.py                             # Streamlit single & batch MW forecaster
├── best_model.pt                      # Best validation checkpoint (state_dict)
├── powerplant_ann_regression.ipynb    # Training, loss curves, evaluation & exports
├── powerplant_data.csv                # Raw 9,568-row dataset
├── powerplant_test_predictions.csv    # Actual vs. predicted test set outputs
├── requirements.txt                   # Runtime dependencies
└── scaler_X.joblib                    # Train-fitted StandardScaler artifact
```

```bash
git clone [https://github.com/ArindamDeka09/powerplant-ann-regression.git](https://github.com/ArindamDeka09/powerplant-ann-regression.git)
cd powerplant-ann-regression
pip install -r requirements.txt
streamlit run app.py
```

## 5. Streamlit App Capabilities
- **Single Operating Point:** Interactive sliders for `AT`, `V`, `AP`, and `RH` returning predicted `PE (MW)`, comparison against the dataset mean (`454.37 MW`), and a reference PE distribution chart.
- **Batch CSV Forecast:** Upload any CSV containing `AT`, `V`, `AP`, and `RH` to generate predictions and download the scored CSV.
