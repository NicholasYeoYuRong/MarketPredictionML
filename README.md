# MarketPredictionML

MarketPredictionML is an experimental stock price forecasting project built with Python and PyTorch. It uses a Long Short-Term Memory (LSTM) neural network, a type of recurrent neural network, to predict the next trading day's closing price from the previous 29 trading days' closing prices.

The project runs in a Jupyter notebook and covers the full experiment: downloading historical prices, preparing sequences, training the model, evaluating predictions, and visualizing errors. Its current scope is historical forecasting evaluation; it does not yet include a deployed service, trading strategy, or separate workflow for generating a new forecast from the latest prices.

## What the project does

- Downloads daily stock data from Yahoo Finance through `yfinance`, starting on January 1, 2020.
- Uses closing prices as the model's only input feature, even though the download also includes open, high, low, and volume data.
- Standardizes prices and creates overlapping windows for supervised learning.
- Trains a two-layer LSTM using the earlier 80% of the windows and evaluates it on the later 20%.
- Converts predictions back to price units and calculates training and testing root mean squared error (RMSE).
- Plots historical prices, actual versus predicted test prices, and absolute prediction errors.

The source currently selects `META`. The learning rate and epoch count were originally tuned for META; other tickers may require different settings. These settings are experimental rather than universally optimal.

## Architecture

All processing currently happens in memory inside `main.ipynb`.

```mermaid
flowchart TD
    A[Yahoo Finance via yfinance] --> B[Daily price DataFrame]
    B --> C[Select Close and apply StandardScaler]
    C --> D[Create overlapping 30-observation windows]
    D --> E[First 29 observations as input; final observation as target]
    E --> F[Chronological split: 80% training / 20% testing]
    F --> G[Two-layer LSTM with 32 hidden units per layer]
    G --> H[Linear layer: 32 values to 1 predicted price]
    H --> I[Inverse scaling to original price units]
    I --> J[RMSE and prediction plots]
```

### Data preparation

`StandardScaler` subtracts the mean and divides by the standard deviation of closing prices. The notebook then constructs overlapping windows of 30 observations. Each window contains both the input and its target:

```text
Days 1-29  -> predict day 30
Days 2-30  -> predict day 31
Days 3-31  -> predict day 32
```

Consequently, `seq_length = 30` produces an input history of **29 trading days**, not 30. The split preserves time order rather than randomly shuffling examples. Each test prediction uses observed historical prices; predictions are not recursively fed back as inputs.

Currently, the scaler is fitted before the train/test split. This introduces information from the test period into preprocessing and is a priority for improvement.

### Model

`PredictionModel` subclasses PyTorch's `nn.Module` and combines `nn.LSTM` with `nn.Linear`:

```text
Input                          [batch size, 29, 1]
    |
Two stacked LSTM layers        32 hidden units per layer
    |
Final time step's output       [batch size, 32]
    |
Linear layer                   32 -> 1
    |
Predicted standardized close   [batch size, 1]
```

The network has **12,961 trainable parameters**. Its hidden and cell states start at zero for each example, so it does not carry memory between separate windows. The 32 hidden units describe the size of its learned internal representation, not a number of days.

### Training configuration

| Setting | Current value |
| --- | --- |
| Input features | Closing price only |
| LSTM layers | 2 |
| Hidden units per layer | 32 |
| Output | One closing-price prediction |
| Loss | Mean squared error (`nn.MSELoss`) |
| Optimizer | Adam |
| Learning rate | `0.015` |
| Epochs | 400 |
| Training batches | One full training batch per epoch |
| Test loss reporting | Every 25 epochs |
| Device | CUDA when available; otherwise CPU |

Training runs for a fixed number of epochs. There is currently no separate validation set, early stopping, learning rate scheduler, or automatic hyperparameter search.

### Evaluation and saved outputs

Predictions and targets are converted back to their original price scale before calculating RMSE. RMSE is expressed in price units, not as a percentage. The notebook also plots absolute errors with the test RMSE as a reference line.

**The saved notebook outputs show SPY, while the source currently selects META.** The stored training RMSE of approximately `4.56` and testing RMSE of approximately `20.45` should therefore be treated as previous experiment outputs, not verified results for the current META configuration. Restart the kernel and run all cells to produce outputs for the selected ticker. Results can change with the downloaded date range and random model initialization.

## Repository structure

```text
MarketPredictionML/
|-- main.ipynb                    # Data preparation, model, training, evaluation, and plots
|-- main.py                       # Starter script; only prints a greeting
|-- pyproject.toml                # Project metadata and direct dependencies
|-- uv.lock                       # Locked dependency resolutions
|-- README.md                     # Project documentation
|-- .gitignore                    # Local environment and cache exclusions
`-- images/
    |-- How_RNN_Layers_Work.png   # Educational RNN diagram
    `-- RNN_LSTM.png              # Educational memory-state diagram
```

The images are supporting learning material and are not inputs to the model. There are currently no separate data-processing modules, model checkpoints, automated tests, API, or user interface.

## Technology stack

| Tool | Purpose |
| --- | --- |
| Python 3.13+ | Project runtime |
| uv | Dependency and environment management |
| JupyterLab | Interactive notebook execution |
| yfinance | Historical price downloads |
| pandas and NumPy | Data manipulation and sequence construction |
| scikit-learn | Standardization and RMSE calculation |
| PyTorch | LSTM model, automatic differentiation, and optimization |
| Matplotlib | Price and error plots |

## Getting started

Prerequisites: `uv`, Python 3.13 or later, and internet access to install dependencies and download price data. A CUDA-capable GPU is optional; the notebook falls back to CPU.

From the project directory:

```powershell
uv sync
uv run jupyter lab
```

1. Open `main.ipynb` in JupyterLab, or use VS Code with a kernel from the project's environment.
2. Set `ticker` in the data-download cell to the symbol you want to investigate.
3. Review the download start date, learning rate, and epoch count as needed.
4. Restart the kernel and run all cells in order.
5. Inspect the RMSE values and comparison plots.

The notebook changes variable types during evaluation and modifies the price DataFrame during scaling, so running individual cells repeatedly or out of order can produce errors or inconsistent state. Running `main.py` does not execute the forecasting experiment.

## What can be improved

### 1. Correct data preparation and date alignment

- **Fit the scaler on training data only.** Transform later periods with that fitted scaler to prevent test-period information from entering preprocessing.
- **Include the final valid window.** The current `range(len(df) - seq_length)` omits one possible example and leaves the most recent observation unused as a target.
- **Keep target dates with each window.** The current plot uses the final `len(y_test)` dates, shifting displayed targets and predictions one observation later than their actual dates.
- **Validate downloaded data.** Handle empty downloads, missing prices, and unexpected column layouts explicitly.

### 2. Make evaluation more reliable

- Add a chronological validation period for selecting hyperparameters and reserve the test period for final evaluation.
- Compare the LSTM against a baseline that predicts the next close as the latest observed close.
- Use walk-forward evaluation across multiple periods and tickers to assess whether performance holds beyond one split.
- Add metrics such as mean absolute error alongside RMSE. If trading performance becomes a goal, evaluate an explicit strategy with transaction costs separately from price accuracy.

### 3. Improve training and inference

- Restore `model.train()` after evaluation inside the training loop. The current architecture has no dropout, so this has limited effect today, but it matters when adding mode-sensitive layers.
- Use `torch.no_grad()` for final inference and recompute both training and testing predictions after the last parameter update.
- Consider early stopping, learning rate scheduling, gradient clipping, and mini-batches as dataset size and experiment complexity grow.
- Create hidden and cell states on the input tensor's device rather than relying on a global variable.
- Keep tensor targets separate from inverse-transformed NumPy arrays so evaluation does not overwrite training variables.

### 4. Make experiments reproducible

- Set random seeds and record the ticker, date range, configuration, and metrics for each run.
- Save a snapshot of downloaded data and explicitly configure download options such as price adjustment.
- Save model weights together with the fitted scaler and model configuration.
- Refresh notebook outputs after configuration changes so saved tables, plots, and metrics describe the same experiment.

### 5. Improve project structure and usability

- Extract data preparation, model definition, training, and inference into Python modules, keeping the notebook for exploration and visualization.
- Replace the placeholder `main.py` with a command-line entry point that accepts a ticker and experiment settings.
- Add tests for sequence construction, chronological boundaries, scaler fitting, tensor shapes, and prediction-date alignment.
- Add a prediction workflow that loads saved artifacts and forecasts the next close from the latest observed prices.

### 6. Explore additional modeling choices

- Evaluate whether volume, returns, technical indicators, or other historical features improve performance over closing prices alone.
- Compare predicting returns or price changes with predicting absolute price levels.
- Compare the LSTM with simpler forecasting models before increasing network complexity.
- Update feature construction, scaling, and `input_dim` together when adding inputs, and ensure every feature is available at prediction time.
