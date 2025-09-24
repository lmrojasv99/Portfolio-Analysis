import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.optimize import minimize
import yfinance as yf


def min_variance_weights(Sigma, ret_obj,n,mu):
    Sigma_inv = np.linalg.inv(Sigma)
    unos = np.ones(n)
    A = unos.T @ Sigma_inv @ mu
    B = mu.T @ Sigma_inv @ mu
    C = unos.T @ Sigma_inv @ unos
    D = B*C - A*A

    lamb=(C*ret_obj-A)/D
    gamma=(B-A*ret_obj)/D
    w = Sigma_inv @ (lamb *  mu+ gamma * unos)

    return w


def tangent_portfolio(mu, Sigma, rf):
    unos = np.ones(len(mu))
    Sigma_inv = np.linalg.inv(Sigma)
    excess_returns = mu - rf
    w_p = (Sigma_inv @ excess_returns)/(unos @ (Sigma_inv @ excess_returns))
    E_p = rf + w_p.T @ excess_returns
    sigma_p = np.sqrt(w_p.T @ Sigma @ w_p)
    return w_p, E_p, sigma_p


def efficient_frontier(mu, Sigma, n_points=100):
    unos = np.ones(len(mu))
    Sigma_inv = np.linalg.inv(Sigma)
    A = unos.T @ Sigma_inv @ mu
    B = mu.T @ Sigma_inv @ mu
    C = unos.T @ Sigma_inv @ unos
    D = B*C - A*A

    target_returns = np.linspace(min(mu), max(mu)*1.5, n_points)
    #target_returns = np.linspace(min(mu), max(mu), n_points)
    volatilities = []

    for r in target_returns:
        lambda_ = (C*r - A) / D
        gamma_ = (B - A*r) / D
        w = Sigma_inv @ (lambda_ * mu + gamma_ * unos)
        sigma = np.sqrt(w.T @ Sigma @ w)
        volatilities.append(sigma)

    return target_returns, volatilities

def tangent_portfolio(mu, Sigma, rf):
    unos = np.ones(len(mu))
    Sigma_inv = np.linalg.inv(Sigma)
    excess_returns = mu - rf
    w_p = (Sigma_inv @ excess_returns)/(unos @ (Sigma_inv @ excess_returns))
    E_p = rf + w_p.T @ excess_returns
    sigma_p = np.sqrt(w_p.T @ Sigma @ w_p)
    return w_p, E_p, sigma_p

def portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate):
    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (port_return - risk_free_rate) / port_vol
    return port_return, port_vol, sharpe

def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    return -portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)[2]

def optimize_portfolio(mean_returns, cov_matrix, risk_free_rate):
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix, risk_free_rate)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((-1, 1) for _ in range(num_assets))
    result = minimize(neg_sharpe_ratio, num_assets*[1./num_assets], args=args,
                      method='SLSQP', bounds=bounds, constraints=constraints) # Especifica el algoritmo de optimización (Sequential Least Squares Programming)
    return result.x

def semivariance(returns, threshold=0):
    downside_returns = returns[returns < threshold]
    semivar = np.mean((downside_returns - threshold)**2)
    return semivar

def historical_var(returns, alpha=0.05):
    var = np.percentile(returns, 100 * alpha)
    return var

def historical_cvar(returns, alpha=0.05):
    var = historical_var(returns, alpha)
    downside_returns = returns[returns <= var]
    cvar = np.mean(downside_returns)
    return float(cvar)

def omega_ratio(returns, threshold=0):
    gains = returns[returns > threshold] - threshold
    losses = threshold - returns[returns < threshold]

    sum_losses = losses.sum()
    sum_gains = gains.sum()

    if hasattr(sum_losses, 'iloc'):
        sum_losses = float(sum_losses.iloc[0])
    elif hasattr(sum_losses, 'item'):
        sum_losses = float(sum_losses.item())
    else:
        sum_losses = float(sum_losses)

    if hasattr(sum_gains, 'iloc'):
        sum_gains = float(sum_gains.iloc[0])
    elif hasattr(sum_gains, 'item'):
        sum_gains = float(sum_gains.item())
    else:
        sum_gains = float(sum_gains)

    if sum_losses == 0:
        return np.inf
    omega = sum_gains / sum_losses
    return omega

def plot_efficient_frontier(mu, Sigma, rf, tickers, figsize=(10, 6)):
    """
    Plots the efficient frontier along with individual assets, tangent portfolio and CML.
    
    Parameters:
    - mu: expected returns of individual assets
    - Sigma: covariance matrix
    - rf: risk-free rate
    - tickers: asset names
    - figsize: tuple with figure size (width, height)
    
    Usage example:
    plot_efficient_frontier(mu, Sigma, rf, tickers)
    plt.show()
    """
    # Calculate efficient frontier
    target_returns, eff_vols = efficient_frontier(mu, Sigma, n_points=100)
    
    # Calculate tangent portfolio
    w_p, E_p, sigma_p = tangent_portfolio(mu, Sigma, rf)
    
    # Calculate individual volatilities
    volatilities = np.sqrt(np.diag(Sigma))
    
    plt.figure(figsize=figsize)
    
    # Efficient frontier
    plt.plot(eff_vols, target_returns, label='Efficient Frontier', color='blue')

    # Individual assets
    for i, ticker in enumerate(tickers):
        plt.scatter(volatilities[i], mu[i], label=ticker)

    # Tangent portfolio
    plt.scatter(sigma_p, E_p, color='red', s=100, marker='*', label='Tangent Portfolio')

    # Capital Market Line (CML)
    x_cml = np.linspace(0, 2*sigma_p, 100)
    y_cml = rf + ((E_p - rf) / sigma_p) * x_cml
    plt.plot(x_cml, y_cml, 'r--', label='Capital Market Line (CML)')

    plt.xlabel('Risk (Annual Standard Deviation)')
    plt.ylabel('Expected Annual Return')
    plt.title('Efficient Frontier with CML and Tangent Portfolio')
    plt.grid(True)
    plt.legend()
    
    # Return calculated values along with the figure
    return {
        'figure': plt.gcf(),
        'tangent_weights': w_p,
        'tangent_return': E_p,
        'tangent_volatility': sigma_p,
        'frontier_returns': target_returns,
        'frontier_volatilities': eff_vols
    }

def get_data(tickers, start_date, end_date, rf=0.05):
    """
    Obtains and prepares financial data for portfolio analysis.
    
    Parameters:
    - tickers: list of stock symbols
    - start_date: start date in 'YYYY-MM-DD' format
    - end_date: end date in 'YYYY-MM-DD' format
    - rf: annual risk-free rate (default: 0.05)
    """
    # Download prices
    data = yf.download(tickers, start=start_date, end=end_date)['Close']
    
    # Daily logarithmic returns
    returns = np.log(data / data.shift(1)).dropna()
    
    # Basic statistics
    mu = returns.mean() * 252  # expected annual return
    Sigma = returns.cov() * 252  # annual covariance matrix
    volatilities = np.sqrt(np.diag(Sigma))  # annual standard deviations
    n = len(mu)
    
    # Create statistics table
    statistics_table = pd.DataFrame({
        'Asset': tickers,
        'Expected Annual Return (%)': (mu * 100).round(2),
        'Annual Volatility (%)': (volatilities * 100).round(2)
    }).set_index('Asset')
    
    print("\nAsset statistics:")
    print(statistics_table.to_string())
    
    return returns, mu, Sigma, volatilities, n, rf
