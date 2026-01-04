"""
Strategy Backtesting Engine
Test trading strategies on historical data with comprehensive performance metrics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Callable
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BacktestEngine:
    """Backtest trading strategies on historical data."""
    
    def __init__(self, df: pd.DataFrame,  initial_capital: float = 100000):
        """
        Args:
            df: DataFrame with OHLCV data and indicators
            initial_capital: Starting capital for backtest
        """
        self.df = df.copy()
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.trades = []
        self.equity_curve = []
    
    def run_strategy_backtest(self, strategy: str, params: Dict = None) -> Dict:
        """
        Run backtest for a specific strategy.
        
        Args:
            strategy: 'buy_hold' | 'ma_crossover' | 'rsi' | 'custom'
            params: Strategy-specific parameters
        
        Returns:
            Complete backtest results
        """
        if strategy == 'buy_hold':
            return self._backtest_buy_hold()
        elif strategy == 'ma_crossover':
            return self._backtest_ma_crossover(params or {})
        elif strategy == 'rsi':
            return self._backtest_rsi(params or {})
        else:
            logger.error(f"Unknown strategy: {strategy}")
            return {}
    
    def _backtest_buy_hold(self) -> Dict:
        """
        Simple buy and hold strategy.
        Buy at start, hold until end.
        """
        start_price = self.df['Close'].iloc[0]
        end_price = self.df['Close'].iloc[-1]
        shares = self.initial_capital / start_price
        final_value = shares * end_price
        
        # Record trades
        self.trades = [
            {
                'type': 'BUY',
                'date': self.df.index[0],
                'price': start_price,
                'shares': shares,
                'capital': self.initial_capital
            },
            {
                'type': 'SELL',
                'date': self.df.index[-1],
                'price': end_price,
                'shares': shares,
                'capital': final_value
            }
        ]
        
        # Generate equity curve
        self.equity_curve = [
            {'date': date, 'value': shares * row['Close']}
            for date, row in self.df.iterrows()
        ]
        
        return self._calculate_metrics(self.equity_curve)
    
    def _backtest_ma_crossover(self, params: Dict) -> Dict:
        """
        Moving average crossover strategy.
        Buy when fast MA crosses above slow MA, sell when opposite.
        """
        fast_period = params.get('fast_period', 50)
        slow_period = params.get('slow_period', 200)
        
        # Calculate MAs if not present
        if f'SMA_{fast_period}' not in self.df.columns:
            self.df[f'SMA_{fast_period}'] = self.df['Close'].rolling(window=fast_period).mean()
        if f'SMA_{slow_period}' not in self.df.columns:
            self.df[f'SMA_{slow_period}'] = self.df['Close'].rolling(window=slow_period).mean()
        
        # Remove NaN rows
        df_clean = self.df.dropna()
        
        position = 0  # 0 = no position, 1 = long
        shares = 0
        self.current_capital = self.initial_capital
        self.trades = []
        self.equity_curve = []
        
        for idx, (date, row) in enumerate(df_clean.iterrows()):
            fast_ma = row[f'SMA_{fast_period}']
            slow_ma = row[f'SMA_{slow_period}']
            price = row['Close']
            
            # Generate signals
            if position == 0 and fast_ma > slow_ma:  # Buy signal
                shares = self.current_capital / price
                position = 1
                self.trades.append({
                    'type': 'BUY',
                    'date': date,
                    'price': price,
                    'shares': shares,
                    'capital': self.current_capital
                })
                self.current_capital = 0
            
            elif position == 1 and fast_ma < slow_ma:  # Sell signal
                self.current_capital = shares * price
                position = 0
                self.trades.append({
                    'type': 'SELL',
                    'date': date,
                    'price': price,
                    'shares': shares,
                    'capital': self.current_capital
                })
                shares = 0
            
            # Update equity curve
            if position == 1:
                equity = shares * price
            else:
                equity = self.current_capital
            
            self.equity_curve.append({
                'date': date,
                'value': equity
            })
        
        # Close final position if still open
        if position == 1:
            final_price = df_clean['Close'].iloc[-1]
            self.current_capital = shares * final_price
            self.trades.append({
                'type': 'SELL',
                'date': df_clean.index[-1],
                'price': final_price,
                'shares': shares,
                'capital': self.current_capital
            })
        
        return self._calculate_metrics(self.equity_curve)
    
    def _backtest_rsi(self, params: Dict) -> Dict:
        """
        RSI-based strategy.
        Buy when RSI < oversold, sell when RSI > overbought.
        """
        oversold = params.get('oversold', 30)
        overbought = params.get('overbought', 70)
        
        # Ensure RSI exists
        if 'RSI' not in self.df.columns:
            # Calculate RSI
            delta = self.df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            self.df['RSI'] = 100 - (100 / (1 + rs))
        
        df_clean = self.df.dropna()
        
        position = 0
        shares = 0
        self.current_capital = self.initial_capital
        self.trades = []
        self.equity_curve = []
        
        for date, row in df_clean.iterrows():
            rsi = row['RSI']
            price = row['Close']
            
            # Generate signals
            if position == 0 and rsi < oversold:  # Buy signal
                shares = self.current_capital / price
                position = 1
                self.trades.append({
                    'type': 'BUY',
                    'date': date,
                    'price': price,
                    'shares': shares,
                    'capital': self.current_capital
                })
                self.current_capital = 0
            
            elif position == 1 and rsi > overbought:  # Sell signal
                self.current_capital = shares * price
                position = 0
                self.trades.append({
                    'type': 'SELL',
                    'date': date,
                    'price': price,
                    'shares': shares,
                    'capital': self.current_capital
                })
                shares = 0
            
            # Update equity curve
            if position == 1:
                equity = shares * price
            else:
                equity = self.current_capital
            
            self.equity_curve.append({
                'date': date,
                'value': equity
            })
        
        # Close final position
        if position == 1:
            final_price = df_clean['Close'].iloc[-1]
            self.current_capital = shares * final_price
            self.trades.append({
                'type': 'SELL',
                'date': df_clean.index[-1],
                'price': final_price,
                'shares': shares,
                'capital': self.current_capital
            })
        
        return self._calculate_metrics(self.equity_curve)
    
    def _calculate_metrics(self, equity_curve: List[Dict]) -> Dict:
        """
        Calculate comprehensive performance metrics.
        
        Returns:
            {
                'total_return': float,
                'cagr': float,
                'sharpe_ratio': float,
                'max_drawdown': float,
                'win_rate': float,
                'total_trades': int,
                'winning_trades': int,
                'losing_trades': int,
                'avg_win': float,
                'avg_loss': float,
                'profit_factor': float
            }
        """
        if not equity_curve:
            return {}
        
        # Total return
        final_value = equity_curve[-1]['value']
        total_return = ((final_value - self.initial_capital) / self.initial_capital) * 100
        
        # CAGR (Compound Annual Growth Rate)
        days = (equity_curve[-1]['date'] - equity_curve[0]['date']).days
        years = days / 365.25
        cagr = (((final_value / self.initial_capital) ** (1 / years)) - 1) * 100 if years > 0 else 0
        
        # Sharpe Ratio
        equity_values = [point['value'] for point in equity_curve]
        returns = pd.Series(equity_values).pct_change().dropna()
        sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        
        # Max Drawdown
        equity_series = pd.Series(equity_values)
        running_max = equity_series.expanding().max()
        drawdown = (equity_series - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Trade analysis
        buy_trades = [t for t in self.trades if t['type'] == 'BUY']
        sell_trades = [t for t in self.trades if t['type'] == 'SELL']
        
        winning_trades = 0
        losing_trades = 0
        wins = []
        losses = []
        
        for i in range(min(len(buy_trades), len(sell_trades))):
            pnl = (sell_trades[i]['price'] - buy_trades[i]['price']) / buy_trades[i]['price']
            if pnl > 0:
                winning_trades += 1
                wins.append(pnl * 100)
            else:
                losing_trades += 1
                losses.append(abs(pnl * 100))
        
        total_trades = winning_trades + losing_trades
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        profit_factor = (avg_win * winning_trades) / (avg_loss * losing_trades) if (avg_loss * losing_trades) > 0 else 0
        
        return {
            'total_return': round(total_return, 2),
            'cagr': round(cagr, 2),
            'sharpe_ratio': round(sharpe_ratio, 2),
            'max_drawdown': round(max_drawdown, 2),
            'win_rate': round(win_rate, 2),
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'profit_factor': round(profit_factor, 2),
            'final_value': round(final_value, 2),
            'equity_curve': equity_curve,
            'trades': self.trades
        }
    
    def generate_backtest_report(self, strategy: str, params: Dict = None) -> Dict:
        """
        Generate comprehensive backtest report.
        
        Returns:
            Complete backtest analysis with metrics and visualizations
        """
        results = self.run_strategy_backtest(strategy, params)
        
        # Add strategy info
        results['strategy'] = strategy
        results['strategy_params'] = params or {}
        results['initial_capital'] = self.initial_capital
        results['backtest_period'] = f"{self.df.index[0].strftime('%Y-%m-%d')} to {self.df.index[-1].strftime('%Y-%m-%d')}"
        
        # Performance rating
        if results.get('total_return', 0) > 20 and results.get('sharpe_ratio', 0) > 1:
            results['performance_rating'] = 'Excellent'
        elif results.get('total_return', 0) > 10 and results.get('sharpe_ratio', 0) > 0.5:
            results['performance_rating'] = 'Good'
        elif results.get('total_return', 0) > 0:
            results['performance_rating'] = 'Average'
        else:
            results['performance_rating'] = 'Poor'
        
        return results
