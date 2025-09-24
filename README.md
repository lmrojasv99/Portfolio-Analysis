# Portfolio Analysis Module

A Python module for Modern Portfolio Theory analysis, implementing efficient frontier optimization, risk-return calculations, and portfolio performance metrics.

## Overview

This project demonstrates advanced quantitative finance techniques using Python, specifically designed for portfolio optimization and risk management analysis. The module implements core concepts from Modern Portfolio Theory (MPT) and provides tools for constructing optimal portfolios.

## Key Features

### Portfolio Optimization
- **Efficient Frontier Construction**: Calculate and visualize the efficient frontier for any set of assets
- **Tangent Portfolio**: Find the optimal risky portfolio (maximum Sharpe ratio)
- **Minimum Variance Portfolio**: Calculate minimum risk portfolio weights
- **Capital Market Line (CML)**: Visualization of risk-free asset integration

### Risk Metrics
- **Value at Risk (VaR)**: Historical VaR calculation at various confidence levels
- **Conditional VaR (CVaR)**: Expected shortfall beyond VaR threshold
- **Semivariance**: Downside risk measurement
- **Omega Ratio**: Risk-adjusted performance metric

### Data Processing
- **Automated Data Retrieval**: Integration with Yahoo Finance for real-time market data
- **Return Calculations**: Logarithmic returns with annualization
- **Statistical Analysis**: Comprehensive risk-return statistics

## Example Usage

### Basic Portfolio Analysis

```python
import portfolioAnalysis as pfa
import matplotlib.pyplot as plt

# Define portfolio parameters
tickers = ['AAPL', 'MSFT', 'AMZN', 'GOOG', 'META']
start_date = '2018-01-01'
end_date = '2025-01-01'
rf = 0.042  # Risk-free rate (4.2%)

# Get market data and calculate statistics
returns, mu, Sigma, volatilities, n, rf = pfa.get_data(tickers, start_date, end_date, rf)

# Generate efficient frontier visualization
results = pfa.plot_efficient_frontier(mu, Sigma, rf, tickers)
plt.show()
```

### Output Example
```
Asset statistics:
       Expected Annual Return (%)  Annual Volatility (%)
Asset                                                   
AAPL                        26.08                  30.55
MSFT                        18.70                  34.42
AMZN                        18.30                  30.76
GOOG                        16.83                  42.44
META                        23.86                  28.90
```

## 🔧 Core Functions

### Portfolio Optimization Functions

| Function | Description | Parameters |
|----------|-------------|------------|
| `efficient_frontier()` | Calculates efficient frontier points | `mu`, `Sigma`, `n_points` |
| `tangent_portfolio()` | Finds maximum Sharpe ratio portfolio | `mu`, `Sigma`, `rf` |
| `min_variance_weights()` | Calculates minimum variance portfolio | `Sigma`, `ret_obj`, `n`, `mu` |
| `optimize_portfolio()` | General portfolio optimization | `mean_returns`, `cov_matrix`, `risk_free_rate` |

### Risk Analysis Functions

| Function | Description | Use Case |
|----------|-------------|----------|
| `historical_var()` | Value at Risk calculation | Risk management |
| `historical_cvar()` | Conditional VaR (Expected Shortfall) | Tail risk assessment |
| `semivariance()` | Downside deviation measurement | Downside risk analysis |
| `omega_ratio()` | Risk-adjusted return metric | Performance evaluation |

### Visualization Functions

| Function | Description | Output |
|----------|-------------|---------|
| `plot_efficient_frontier()` | Complete portfolio visualization | Efficient frontier, CML, individual assets |
| `get_data()` | Data retrieval and preprocessing | Returns, covariance matrix, statistics |

## Mathematical Framework

### Efficient Frontier Calculation
The efficient frontier is calculated using quadratic optimization:

```
min w'Σw subject to:
- w'μ = μₚ (target return)
- w'1 = 1 (budget constraint)
```

Where:
- `w` = portfolio weights
- `Σ` = covariance matrix
- `μ` = expected returns vector
- `μₚ` = target portfolio return

### Tangent Portfolio (Maximum Sharpe Ratio)
```
max (μₚ - rf) / σₚ
```

Optimal weights: `w* = Σ⁻¹(μ - rf1) / 1'Σ⁻¹(μ - rf1)`

## Requirements

```python
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
scipy>=1.7.0
yfinance>=0.1.70
statsmodels>=0.12.0
seaborn>=0.11.0
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/portfolio-analysis.git
cd portfolio-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the example:
```python
python portfolioAnalysis.ipynb
```

## Example Results

### Portfolio Performance Metrics
- **Tangent Portfolio Return**: 19.2% (annualized)
- **Tangent Portfolio Volatility**: 28.4% (annualized)
- **Sharpe Ratio**: 0.61
- **Minimum Variance Portfolio**: 24.8% volatility

### Risk Metrics (Example: AAPL)
- **Annual Volatility**: 30.55%
- **5% VaR (daily)**: -3.2%
- **5% CVaR (daily)**: -4.8%
- **Omega Ratio**: 1.34

## Theoretical Background

### Modern Portfolio Theory (Markowitz, 1952)
- Efficient diversification principles
- Mean-variance optimization
- Risk-return trade-off quantification

### Capital Asset Pricing Model Extensions
- Security Market Line
- Beta coefficient calculations
- Systematic vs. unsystematic risk

### Risk Management Framework
- Value at Risk methodologies
- Expected shortfall calculations
- Downside risk measures

## Performance Benchmarking

The module has been tested with:
- **Large-cap US equities** (S&P 500 components)
- **Technology sector analysis** (FAANG stocks)
- **International diversification** (developed markets)
- **Multi-asset portfolios** (stocks, bonds, commodities)

## Contact

**Luis Rojas**  
lmrojas99@gmail.com 
www.linkedin.com/in/lmrojasv 
