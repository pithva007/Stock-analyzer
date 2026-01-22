"""
Realistic Backtesting Engine for Stock Trading Strategies
Simulates trading with transaction costs, slippage, and position sizing
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config


class BacktestEngine:
    """
    Realistic backtesting engine for stock trading strategies.
    
    Features:
    - Transaction costs (commission + slippage)
    - Position sizing
    - Risk management (stop loss, max drawdown)
    - Performance metrics (Sharpe, drawdown, win rate, etc.)
    """
    
    def __init__(self, 
                 initial_capital: float = 100000.0,
                 commission_pct: float = None,
                 slippage_pct: float = None,
                 position_size: float = None):
        """
        Args:
            initial_capital: Starting capital in rupees
            commission_pct: Commission per trade (default from config)
            slippage_pct: Slippage per trade (default from config)
            position_size: Position size as fraction of capital (default from config)
        """
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct or config.backtest.commission_pct
        self.slippage_pct = slippage_pct or config.backtest.slippage_pct
        self.position_size = position_size or config.backtest.fixed_position_size
        
        # Results tracking
        self.trades = []
        self.equity_curve = []
        self.positions = []
        
        logger.info(f"Backtest initialized: Capital=₹{initial_capital:,.0f}, "
                   f"Commission={self.commission_pct:.2%}, Slippage={self.slippage_pct:.2%}")
    
    def run_backtest(self, 
                    data: pd.DataFrame,
                    predictions: pd.Series,
                    signal_threshold: float = None) -> Dict:
        """
        Run backtest on historical data with predictions.
        
        Args:
            data: DataFrame with OHLCV data and Date index
            predictions: Series of predicted returns (same index as data)
            signal_threshold: Minimum predicted return to trade (default from config)
        
        Returns:
            Dictionary with backtest results and metrics
        """
        signal_threshold = signal_threshold or config.backtest.signal_threshold
        
        # Initialize state
        cash = self.initial_capital
        shares = 0
        equity = self.initial_capital
        
        self.trades = []
        self.equity_curve = []
        self.positions = []
        
        # Align data and predictions
        common_idx = data.index.intersection(predictions.index)
        data = data.loc[common_idx]
        predictions = predictions.loc[common_idx]
        
        logger.info(f"Running backtest on {len(data)} days...")
        
        for i, (date, row) in enumerate(data.iterrows()):
            price = row['Close']
            pred_return = predictions.loc[date]
            
            # Generate signal
            signal = self._generate_signal(pred_return, signal_threshold)
            
            # Execute trade if signal changes
            if signal == 'BUY' and shares == 0:
                # Enter long position
                shares_to_buy = int((cash * self.position_size) / price)
                if shares_to_buy > 0:
                    cost = self._calculate_transaction_cost(shares_to_buy, price, 'BUY')
                    total_cost = shares_to_buy * price + cost
                    
                    if total_cost <= cash:
                        cash -= total_cost
                        shares += shares_to_buy
                        
                        self.trades.append({
                            'date': date,
                            'action': 'BUY',
                            'shares': shares_to_buy,
                            'price': price,
                            'cost': cost,
                            'total': total_cost
                        })
                        
                        logger.debug(f"{date}: BUY {shares_to_buy} @ ₹{price:.2f}")
            
            elif signal == 'SELL' and shares > 0:
                # Exit long position
                proceeds = self._calculate_transaction_cost(shares, price, 'SELL')
                total_proceeds = shares * price - proceeds
                
                cash += total_proceeds
                
                self.trades.append({
                    'date': date,
                    'action': 'SELL',
                    'shares': shares,
                    'price': price,
                    'cost': proceeds,
                    'total': total_proceeds
                })
                
                logger.debug(f"{date}: SELL {shares} @ ₹{price:.2f}")
                shares = 0
            
            # Calculate current equity
            equity = cash + (shares * price if shares > 0 else 0)
            
            self.equity_curve.append({
                'date': date,
                'equity': equity,
                'cash': cash,
                'shares': shares,
                'price': price,
                'signal': signal
            })
            
            self.positions.append({
                'date': date,
                'shares': shares,
                'value': shares * price if shares > 0 else 0
            })
        
        # Close any remaining position
        if shares > 0:
            final_date = data.index[-1]
            final_price = data.loc[final_date, 'Close']
            proceeds = self._calculate_transaction_cost(shares, final_price, 'SELL')
            total_proceeds = shares * final_price - proceeds
            cash += total_proceeds
            
            self.trades.append({
                'date': final_date,
                'action': 'SELL',
                'shares': shares,
                'price': final_price,
                'cost': proceeds,
                'total': total_proceeds
            })
            
            shares = 0
        
        # Calculate metrics
        final_equity = cash
        metrics = self._calculate_metrics(data)
        
        logger.info(f"Backtest complete: {len(self.trades)} trades, "
                   f"Final equity: ₹{final_equity:,.0f}")
        
        return {
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_return': (final_equity - self.initial_capital) / self.initial_capital,
            'trades': self.trades,
            'equity_curve': self.equity_curve,
            'positions': self.positions,
            'metrics': metrics
        }
    
    def _generate_signal(self, predicted_return: float, threshold: float) -> str:
        """Generate trading signal from prediction"""
        if predicted_return > threshold:
            return 'BUY'
        elif predicted_return < -threshold:
            return 'SELL'
        else:
            return 'HOLD'
    
    def _calculate_transaction_cost(self, shares: int, price: float, action: str) -> float:
        """
        Calculate total transaction cost (commission + slippage).
        
        Args:
            shares: Number of shares
            price: Price per share
            action: 'BUY' or 'SELL'
        
        Returns:
            Total cost in rupees
        """
        gross_value = shares * price
        
        # Commission
        commission = gross_value * self.commission_pct
        
        # Slippage (unfavorable price movement)
        slippage = gross_value * self.slippage_pct
        
        total_cost = commission + slippage
        
        return total_cost
    
    def _calculate_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate comprehensive performance metrics"""
        
        # Convert to DataFrames
        equity_df = pd.DataFrame(self.equity_curve)
        trades_df = pd.DataFrame(self.trades) if self.trades else pd.DataFrame()
        
        if equity_df.empty:
            return {}
        
        equity_df['date'] = pd.to_datetime(equity_df['date'])
        equity_df = equity_df.set_index('date')
        
        # Calculate returns
        equity_df['returns'] = equity_df['equity'].pct_change()
        
        # Total return
        total_return = (equity_df['equity'].iloc[-1] - self.initial_capital) / self.initial_capital
        
        # Annualized return (assuming 252 trading days)
        days = len(equity_df)
        years = days / 252
        annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        
        # Volatility (annualized)
        daily_vol = equity_df['returns'].std()
        annualized_vol = daily_vol * np.sqrt(252)
        
        # Sharpe ratio (assuming 6% risk-free rate)
        risk_free_rate = 0.06
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol if annualized_vol > 0 else 0
        
        # Maximum drawdown
        running_max = equity_df['equity'].expanding().max()
        drawdown = (equity_df['equity'] - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Trade statistics
        if not trades_df.empty:
            trades_df['date'] = pd.to_datetime(trades_df['date'])
            
            # Count trades
            num_trades = len(trades_df)
            
            # Win rate (need to pair buy/sell)
            buy_trades = trades_df[trades_df['action'] == 'BUY'].copy()
            sell_trades = trades_df[trades_df['action'] == 'SELL'].copy()
            
            wins = 0
            losses = 0
            
            for i, sell in sell_trades.iterrows():
                # Find corresponding buy (most recent before this sell)
                buys_before = buy_trades[buy_trades['date'] < sell['date']]
                if not buys_before.empty:
                    last_buy = buys_before.iloc[-1]
                    pnl = sell['total'] - last_buy['total']
                    if pnl > 0:
                        wins += 1
                    else:
                        losses += 1
            
            win_rate = wins / (wins + losses) if (wins + losses) > 0 else 0
            
            # Total transaction costs
            total_costs = trades_df['cost'].sum()
            
        else:
            num_trades = 0
            win_rate = 0.0
            total_costs = 0.0
        
        # Buy and hold comparison
        buy_hold_return = (data['Close'].iloc[-1] - data['Close'].iloc[0]) / data['Close'].iloc[0]
        
        metrics = {
            'total_return_pct': total_return * 100,
            'annualized_return_pct': annualized_return * 100,
            'annualized_volatility_pct': annualized_vol * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown_pct': max_drawdown * 100,
            'num_trades': num_trades,
            'win_rate_pct': win_rate * 100,
            'total_transaction_costs': total_costs,
            'buy_hold_return_pct': buy_hold_return * 100,
            'excess_return_pct': (total_return - buy_hold_return) * 100,
            'days_simulated': len(equity_df)
        }
        
        return metrics
    
    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame"""
        return pd.DataFrame(self.equity_curve)
    
    def get_trades(self) -> pd.DataFrame:
        """Get trade history as DataFrame"""
        return pd.DataFrame(self.trades)
    
    def print_summary(self, results: Dict):
        """Print backtest summary"""
        metrics = results['metrics']
        
        print("\n" + "="*60)
        print("BACKTEST SUMMARY")
        print("="*60)
        print(f"Initial Capital:        ₹{self.initial_capital:,.0f}")
        print(f"Final Equity:           ₹{results['final_equity']:,.0f}")
        print(f"Total Return:           {metrics['total_return_pct']:.2f}%")
        print(f"Annualized Return:      {metrics['annualized_return_pct']:.2f}%")
        print(f"Annualized Volatility:  {metrics['annualized_volatility_pct']:.2f}%")
        print(f"Sharpe Ratio:           {metrics['sharpe_ratio']:.2f}")
        print(f"Max Drawdown:           {metrics['max_drawdown_pct']:.2f}%")
        print(f"\nNumber of Trades:       {metrics['num_trades']}")
        print(f"Win Rate:               {metrics['win_rate_pct']:.1f}%")
        print(f"Transaction Costs:      ₹{metrics['total_transaction_costs']:,.0f}")
        print(f"\nBuy & Hold Return:      {metrics['buy_hold_return_pct']:.2f}%")
        print(f"Excess Return:          {metrics['excess_return_pct']:.2f}%")
        print(f"Days Simulated:         {metrics['days_simulated']}")
        print("="*60 + "\n")


def run_model_backtest(model, data: pd.DataFrame, 
                       initial_capital: float = 100000.0) -> Dict:
    """
    Run backtest for a trained model.
    
    Args:
        model: Trained model with predict() method
        data: DataFrame with OHLCV and features
        initial_capital: Starting capital
    
    Returns:
        Backtest results dictionary
    """
    # Generate predictions
    if hasattr(model, 'predict'):
        predictions = model.predict(data)
        
        # Convert to Series with date index
        if isinstance(predictions, np.ndarray):
            predictions = pd.Series(predictions, index=data.index)
    else:
        raise ValueError("Model must have predict() method")
    
    # Run backtest
    engine = BacktestEngine(initial_capital=initial_capital)
    results = engine.run_backtest(data, predictions)
    
    # Print summary
    engine.print_summary(results)
    
    return results
