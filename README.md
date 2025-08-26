# US CTA Example Pipeline V1

A quantitative equity trading system that uses machine learning to predict stock returns and backtests portfolio strategies.

## Overview

This system implements a rolling validation approach for training a linear regression model on US equity data, then backtests the trained model on out-of-sample data. The model predicts next-day returns based on technical indicators and market context features.

## Features

- **Rolling Validation**: Train on 4-month windows, validate on 1-month windows
- **Technical Indicators**: 100-day Rate of Change, 22-day Simple Moving Average, Dividend Yield
- **Market Context**: SPY-based relative performance features
- **Portfolio Strategy**: Multi-asset allocation with configurable thresholds
- **Gap Detection**: Robust validation of data continuity across symbols

## Dependencies

### System Requirements
- **Python**: 3.10+ (required for type annotations and modern pandas features)
- **Package Manager**: [uv](https://github.com/astral-sh/uv) (fast Python package manager)

### Data Source
- **Norgate Data**: Professional financial data provider
  - [Norgate Data Website](https://norgatedata.com/)
  - Provides adjusted price data, dividend yields, and market data
  - Requires subscription/license

## Installation

1. **Install uv** (if not already installed):
   ```bash
   pip install uv
   ```

2. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd valentine-quant-us-equity
   ```

3. **Install dependencies**:
   ```bash
   uv sync
   ```

4. **Activate virtual environment**:
   ```bash
   # Windows
   .venv\Scripts\activate
   
   # macOS/Linux
   source .venv/bin/activate
   ```

## Configuration

Edit `src/config.py` to customize:
- **Tickers**: List of US equity symbols to trade
- **Date Ranges**: Training, validation, and test periods
- **Model Parameters**: Epochs, batch size, regularization
- **Trading Parameters**: Position sizes, entry/exit thresholds

## Usage

This is a **two-step process**: first train the model, then run the backtest.

### Step 1: Training

Train the model using rolling validation:

```bash
python src/training.py
```

This will:
- Fetch price data for all configured tickers
- Compute technical indicators and features
- Create rolling train/validation splits (4 months train, 1 month validate)
- Train a linear regression model with L1/L2 regularization
- Save the trained model and encoder to `output/` directory

**Output Files**:
- `output/model_saved.keras` - Trained TensorFlow model
- `output/encoder.json` - Feature encoder with scaling parameters

### Step 2: Backtesting

Run the portfolio backtest:

```bash
python src/backtest.py
```

This will:
- Load the trained model and encoder
- Fetch test period data for all tickers
- Generate predictions for each symbol
- Execute portfolio strategy (buy/sell based on predictions)
- Report final portfolio value and trade statistics

## Example Output

### Training Log Example

```
[2025-08-26 09:43:53.332465] INFO: Norgate Data: NorgateData package v1.0.74: Init complete
Built test frame for AAPL: 1419 rows
Built test frame for NVDA: 1419 rows
Built test frame for GOOG: 1419 rows
...
Created 24 rolling train/validation splits
Combined training:   2010-01-04 → 2019-11-29
Combined validation: 2010-05-03 → 2019-12-31
Training samples: 32,564 | Validation samples: 8,222

--- Training (rolling-train combined) / Validating (rolling-val combined) ---
Epoch 1/10
255/255 ━━━━━━━━━━━━━━━━━━━━ 1s 2ms/step - loss: 1.0895 - mae: 0.7167 - val_loss: 0.9830 - val_mae: 0.6724
Epoch 2/10
255/255 ━━━━━━━━━━━━━━━━━━━━ 0s 2ms/step - loss: 1.0258 - mae: 0.6845 - val_loss: 0.9539 - val_mae: 0.6567
...
Epoch 10/10
255/255 ━━━━━━━━━━━━━━━━━━━━ 0s 1ms/step - loss: 0.9993 - mae: 0.6704 - val_loss: 0.9379 - val_mae: 0.6494

--- Final Evaluation ---
Training MAE (std): 0.670234 | Raw: 0.011867
Validation MAE (std): 0.649430 | Raw: 0.011498
Test      MAE (std): 0.899217 | Raw: 0.015921

Saved model  -> output/model_saved.keras
Saved encoder-> output/encoder.json
Input dim = 22 (4 numeric + 18 categorical)
Target scaling: mean=0.00070188, std=0.01770524
```

### Backtest Log Example

```
[2025-08-26 09:44:22.598453] INFO: Norgate Data: NorgateData package v1.0.74: Init complete
Built test frame for AAPL: 1419 rows
Built test frame for NVDA: 1419 rows
Built test frame for GOOG: 1419 rows
...
Master calendar: 1419 trading days
AAPL: data from 2020-01-02 to 2025-08-25
NVDA: data from 2020-01-02 to 2025-08-25
...
All symbols aligned to 1419 trading days
Loading model & encoder...
Generating predictions...
AAPL: 1419/1419 valid predictions
NVDA: 1419/1419 valid predictions
...
Starting Portfolio Value: 100000.00
2020-03-13 Portfolio Value: 89964.40
2020-05-26 Portfolio Value: 117330.37
2020-08-05 Portfolio Value: 150670.46
...
2025-05-15 Portfolio Value: 452624.56
2025-07-29 Portfolio Value: 517558.73
Final Portfolio Value: 533607.43
```

**Key Metrics**:
- **Starting Portfolio**: $100,000
- **Final Portfolio**: $533,607.43
- **Total Return**: 433.6%
- **Test Period**: 2020-01-02 to 2025-08-25 (5.6 years)
- **Symbols**: 18 US equity tickers
- **Data Quality**: All symbols aligned with no gaps

## Project Structure

```
valentine-quant-us-equity/
├── src/
│   ├── config.py              # Configuration parameters
│   ├── training.py            # Model training with rolling validation
│   ├── backtest.py            # Portfolio backtesting
│   ├── encoder.py             # Feature encoding and scaling
│   ├── features_shared.py     # Technical indicator computation
│   └── logger.py              # Logging configuration
├── output/                    # Generated artifacts (models, logs)
├── pyproject.toml            # Project dependencies
└── README.md                 # This file
```

## Data Requirements

- **Price Data**: OHLCV data for all tickers in the test period
- **Dividend Data**: Dividend yield information for yield features
- **Market Data**: SPY data for relative performance features
- **Data Quality**: No gaps in middle of trading periods (gaps at end allowed for delisted companies)

## Model Architecture

- **Input Features**: 4 numeric features + categorical ticker encoding
- **Model**: Linear regression with L1/L2 regularization
- **Target**: Next-day return prediction
- **Validation**: Rolling window cross-validation

## Trading Strategy

- **Entry**: Buy when predicted return ≥ 5 basis points
- **Exit**: Sell when predicted return ≤ 0 basis points
- **Position Sizing**: 10% of portfolio per ticker
- **Risk Management**: No leverage, long-only positions

## Logging

- **Training Logs**: `training.log` - Model training progress and metrics
- **Backtest Logs**: `backtest.log` - Trading decisions and portfolio performance
- **Log Levels**: INFO for important events, DEBUG for detailed analysis

## Troubleshooting

### Common Issues

1. **Norgate Data Access**: Ensure you have valid credentials and subscription
2. **Python Version**: Must use Python 3.10+ for type annotations
3. **Dependencies**: Use `uv sync` to install all required packages
4. **Data Gaps**: System will detect and report missing data issues

### Performance Tips

- Use `uv` for faster dependency management
- Ensure sufficient memory for large datasets
- Consider reducing ticker universe for faster processing

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]

## Disclaimer

This software is for educational and research purposes only. Past performance does not guarantee future results. Always conduct thorough testing before using any trading strategy with real money.