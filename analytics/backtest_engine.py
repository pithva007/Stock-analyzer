"""
Strategy Backtesting Engine
Test trading strategies on historical data with comprehensive performance metrics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BacktestEngine:
    """Backtest trading strategies on historical data with realistic execution costs."""

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = 100000,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        risk_free_rate: float = 0.06,
    ):
        """
        Args:
            df: DataFrame with OHLCV data (Close required; Open used for next-bar fills)
            initial_capital: Starting capital for backtest (> 0)
            commission_pct: Proportional transaction cost per side (e.g. 0.001 = 0.10%)
            slippage_pct: Proportional adverse slippage per side (e.g. 0.0005 = 0.05%)
            risk_free_rate: Annual risk-free rate for Sharpe ratio (default 6%)
        """
        if df is None or df.empty or 'Close' not in df.columns:
            raise ValueError("df must be a non-empty DataFrame containing a 'Close' column")
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if commission_pct < 0 or commission_pct >= 0.1:
            raise ValueError("commission_pct must be in [0, 0.1)")
        if slippage_pct < 0 or slippage_pct >= 0.1:
            raise ValueError("slippage_pct must be in [0, 0.1)")

        self.df = df.copy()
        self.initial_capital = float(initial_capital)
        self.commission_pct = float(commission_pct)
        self.slippage_pct = float(slippage_pct)
        self.risk_free_rate = float(risk_free_rate)
        self.current_capital = self.initial_capital
        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []

    def _buy_fill(self, cash: float, raw_price: float) -> tuple:
        """Apply adverse slippage and commission to a buy fill."""
        exec_price = float(raw_price) * (1.0 + self.slippage_pct)
        net_for_shares = float(cash) / (1.0 + self.commission_pct)
        shares = net_for_shares / exec_price
        commission = float(cash) - net_for_shares
        return exec_price, shares, commission

    def _sell_fill(self, shares: float, raw_price: float) -> tuple:
        """Apply adverse slippage and commission to a sell fill."""
        exec_price = float(raw_price) * (1.0 - self.slippage_pct)
        gross_proceeds = float(shares) * exec_price
        commission = gross_proceeds * self.commission_pct
        net_proceeds = gross_proceeds - commission
        return exec_price, net_proceeds, commission

    def _bar_exec_price(self, row: pd.Series) -> float:
        """Prefer Open price for next-bar execution, falling back to Close."""
        if 'Open' in row.index and pd.notna(row['Open']) and float(row['Open']) > 0:
            return float(row['Open'])
        return float(row['Close'])

    def run_strategy_backtest(self, strategy: str, params: Optional[Dict] = None) -> Dict:
        """
        Run backtest for a specific strategy.

        Supported strategies: 'buy_hold', 'ma_crossover', 'rsi'.
        """
        params = params or {}
        if strategy == 'buy_hold':
            return self._backtest_buy_hold()
        elif strategy == 'ma_crossover':
            return self._backtest_ma_crossover(params)
        elif strategy == 'rsi':
            return self._backtest_rsi(params)
        elif strategy == 'custom':
            raise ValueError(
                "Strategy 'custom' is not implemented yet. Supported strategies: buy_hold, ma_crossover, rsi."
            )
        else:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Supported strategies: buy_hold, ma_crossover, rsi."
            )

    def _backtest_buy_hold(self) -> Dict:
        """Simple buy-and-hold executed on bar 0 Open (or Close) and exited on final Close."""
        df_clean = self.df.dropna(subset=['Close']).copy()
        df_clean = df_clean[df_clean['Close'] > 0]
        if len(df_clean) < 2:
            raise ValueError("Need at least 2 valid price rows for buy_hold backtest")

        entry_raw = self._bar_exec_price(df_clean.iloc[0])
        entry_price, shares, entry_comm = self._buy_fill(self.initial_capital, entry_raw)

        self.trades = [{
            'type': 'BUY',
            'date': df_clean.index[0],
            'price': round(entry_price, 4),
            'shares': round(shares, 6),
            'commission': round(entry_comm, 2),
            'capital': round(self.initial_capital, 2),
        }]

        self.equity_curve = []
        last_idx = len(df_clean) - 1
        for idx, (date, row) in enumerate(df_clean.iterrows()):
            if idx == last_idx:
                exit_price, net_proceeds, exit_comm = self._sell_fill(shares, float(row['Close']))
                self.trades.append({
                    'type': 'SELL',
                    'date': date,
                    'price': round(exit_price, 4),
                    'shares': round(shares, 6),
                    'commission': round(exit_comm, 2),
                    'capital': round(net_proceeds, 2),
                })
                equity = net_proceeds
                self.current_capital = net_proceeds
            else:
                equity = shares * float(row['Close'])
            self.equity_curve.append({'date': date, 'value': float(equity)})

        return self._calculate_metrics(self.equity_curve)

    def _execute_signal_loop(self, df_clean: pd.DataFrame, desired_entries: np.ndarray, desired_exits: np.ndarray) -> Dict:
        """
        Execute signals computed at bar t close on bar t+1 Open (no same-bar lookahead).
        """
        if len(df_clean) < 2:
            raise ValueError("Insufficient valid rows after indicator warmup for backtesting")

        position = 0
        shares = 0.0
        pending_action: Optional[str] = None
        self.current_capital = self.initial_capital
        self.trades = []
        self.equity_curve = []
        last_idx = len(df_clean) - 1

        for idx in range(len(df_clean)):
            date = df_clean.index[idx]
            row = df_clean.iloc[idx]
            close_price = float(row['Close'])
            exec_raw = self._bar_exec_price(row)

            # 1. Execute pending signal generated at previous bar's close
            if pending_action == 'BUY' and position == 0:
                entry_price, shares, comm = self._buy_fill(self.current_capital, exec_raw)
                self.trades.append({
                    'type': 'BUY',
                    'date': date,
                    'price': round(entry_price, 4),
                    'shares': round(shares, 6),
                    'commission': round(comm, 2),
                    'capital': round(self.current_capital, 2),
                })
                self.current_capital = 0.0
                position = 1
            elif pending_action == 'SELL' and position == 1:
                exit_price, net_proceeds, comm = self._sell_fill(shares, exec_raw)
                self.current_capital = net_proceeds
                self.trades.append({
                    'type': 'SELL',
                    'date': date,
                    'price': round(exit_price, 4),
                    'shares': round(shares, 6),
                    'commission': round(comm, 2),
                    'capital': round(net_proceeds, 2),
                })
                shares = 0.0
                position = 0
            pending_action = None

            # 2. Force-close open position on final bar close so net P&L includes exit costs
            if idx == last_idx and position == 1:
                exit_price, net_proceeds, comm = self._sell_fill(shares, close_price)
                self.current_capital = net_proceeds
                self.trades.append({
                    'type': 'SELL',
                    'date': date,
                    'price': round(exit_price, 4),
                    'shares': round(shares, 6),
                    'commission': round(comm, 2),
                    'capital': round(net_proceeds, 2),
                })
                shares = 0.0
                position = 0

            # 3. Record end-of-bar mark-to-market equity
            equity = (shares * close_price) if position == 1 else self.current_capital
            self.equity_curve.append({'date': date, 'value': float(equity)})

            # 4. Schedule signal observed at bar t close for bar t+1 execution
            if idx < last_idx:
                if position == 0 and bool(desired_entries[idx]):
                    pending_action = 'BUY'
                elif position == 1 and bool(desired_exits[idx]):
                    pending_action = 'SELL'

        return self._calculate_metrics(self.equity_curve)

    def _backtest_ma_crossover(self, params: Dict) -> Dict:
        """Moving average crossover executed next bar after close signal."""
        fast_period = int(params.get('fast_period', 50))
        slow_period = int(params.get('slow_period', 200))
        if fast_period <= 0 or slow_period <= 0 or fast_period >= slow_period:
            raise ValueError("Require 0 < fast_period < slow_period")
        if len(self.df) < slow_period + 2:
            raise ValueError(
                f"Insufficient historical data for ma_crossover ({slow_period}-day MA needs at least {slow_period + 2} bars, got {len(self.df)})"
            )

        df = self.df.copy()
        fast_col = f'SMA_{fast_period}'
        slow_col = f'SMA_{slow_period}'
        if fast_col not in df.columns:
            df[fast_col] = df['Close'].rolling(window=fast_period).mean()
        if slow_col not in df.columns:
            df[slow_col] = df['Close'].rolling(window=slow_period).mean()

        df_clean = df.dropna(subset=['Close', fast_col, slow_col])
        df_clean = df_clean[df_clean['Close'] > 0]
        entries = (df_clean[fast_col] > df_clean[slow_col]).to_numpy()
        exits = (df_clean[fast_col] < df_clean[slow_col]).to_numpy()
        return self._execute_signal_loop(df_clean, entries, exits)

    def _backtest_rsi(self, params: Dict) -> Dict:
        """RSI mean-reversion strategy executed next bar after close signal."""
        oversold = float(params.get('oversold', 30))
        overbought = float(params.get('overbought', 70))
        rsi_period = int(params.get('rsi_period', 14))
        if not (0 < oversold < overbought < 100):
            raise ValueError("Require 0 < oversold < overbought < 100")
        if rsi_period < 2:
            raise ValueError("rsi_period must be >= 2")

        df = self.df.copy()
        if 'RSI' not in df.columns:
            delta = df['Close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100.0 - (100.0 / (1.0 + rs))
            rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
            rsi = rsi.where(~((loss == 0) & (gain == 0)), 50.0)
            df['RSI'] = rsi

        df_clean = df.dropna(subset=['Close', 'RSI'])
        df_clean = df_clean[df_clean['Close'] > 0]
        entries = (df_clean['RSI'] < oversold).to_numpy()
        exits = (df_clean['RSI'] > overbought).to_numpy()
        return self._execute_signal_loop(df_clean, entries, exits)

    def _calculate_metrics(self, equity_curve: List[Dict]) -> Dict:
        """Calculate comprehensive net-of-cost performance metrics."""
        if not equity_curve:
            return {}

        final_value = float(equity_curve[-1]['value'])
        total_return = ((final_value - self.initial_capital) / self.initial_capital) * 100.0

        # CAGR (guard against non-positive years or non-positive ending equity)
        start_dt, end_dt = equity_curve[0]['date'], equity_curve[-1]['date']
        if hasattr(end_dt - start_dt, 'days'):
            days = (end_dt - start_dt).days
        else:
            days = 0
        years = days / 365.25
        if years > 0 and final_value > 0:
            cagr = (((final_value / self.initial_capital) ** (1.0 / years)) - 1.0) * 100.0
        elif final_value <= 0:
            cagr = -100.0
        else:
            cagr = 0.0

        # Risk-free-adjusted annualized Sharpe Ratio
        equity_values = [float(point['value']) for point in equity_curve]
        returns = pd.Series(equity_values, dtype=float).pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        rf_daily = self.risk_free_rate / 252.0
        if len(returns) >= 2 and returns.std(ddof=1) > 0:
            excess_returns = returns - rf_daily
            sharpe_ratio = float((excess_returns.mean() / returns.std(ddof=1)) * np.sqrt(252))
        else:
            sharpe_ratio = 0.0

        # Max Drawdown
        equity_series = pd.Series(equity_values, dtype=float)
        running_max = equity_series.expanding().max()
        drawdown = (equity_series - running_max) / running_max.replace(0, np.nan)
        max_drawdown = float(drawdown.min() * 100.0) if not drawdown.dropna().empty else 0.0

        # Net round-trip trade analysis (capital out vs capital back in, after costs)
        buy_trades = [t for t in self.trades if t['type'] == 'BUY']
        sell_trades = [t for t in self.trades if t['type'] == 'SELL']
        total_commission = sum(float(t.get('commission', 0.0)) for t in self.trades)

        winning_trades = 0
        losing_trades = 0
        wins_pct: List[float] = []
        losses_pct: List[float] = []
        gross_profit = 0.0
        gross_loss = 0.0

        for buy_t, sell_t in zip(buy_trades, sell_trades):
            cap_in = float(buy_t['capital'])
            cap_out = float(sell_t['capital'])
            pnl_abs = cap_out - cap_in
            pnl_pct = (pnl_abs / cap_in * 100.0) if cap_in > 0 else 0.0
            if pnl_abs > 0:
                winning_trades += 1
                wins_pct.append(pnl_pct)
                gross_profit += pnl_abs
            else:
                losing_trades += 1
                losses_pct.append(abs(pnl_pct))
                gross_loss += abs(pnl_abs)

        total_trades = winning_trades + losing_trades
        win_rate = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0
        avg_win = float(np.mean(wins_pct)) if wins_pct else 0.0
        avg_loss = float(np.mean(losses_pct)) if losses_pct else 0.0

        if gross_loss > 0:
            profit_factor: Optional[float] = round(gross_profit / gross_loss, 2)
            profit_factor_infinite = False
        elif gross_profit > 0:
            profit_factor = None
            profit_factor_infinite = True
        else:
            profit_factor = None
            profit_factor_infinite = False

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
            'profit_factor': profit_factor,
            'profit_factor_infinite': profit_factor_infinite,
            'total_commission': round(total_commission, 2),
            'final_value': round(final_value, 2),
            'equity_curve': equity_curve,
            'trades': self.trades
        }

    def generate_backtest_report(self, strategy: str, params: Optional[Dict] = None) -> Dict:
        """Generate comprehensive backtest report with execution assumptions."""
        results = self.run_strategy_backtest(strategy, params)

        start_label = self.df.index[0].strftime('%Y-%m-%d') if hasattr(self.df.index[0], 'strftime') else str(self.df.index[0])
        end_label = self.df.index[-1].strftime('%Y-%m-%d') if hasattr(self.df.index[-1], 'strftime') else str(self.df.index[-1])

        results['strategy'] = strategy
        results['strategy_params'] = params or {}
        results['initial_capital'] = self.initial_capital
        results['backtest_period'] = f"{start_label} to {end_label}"
        results['execution_assumptions'] = {
            'execution_model': 'next_bar_open' if 'Open' in self.df.columns else 'next_bar_close',
            'commission_pct_per_side': round(self.commission_pct * 100, 4),
            'slippage_pct_per_side': round(self.slippage_pct * 100, 4),
            'risk_free_rate_pct': round(self.risk_free_rate * 100, 2),
        }

        if results.get('total_return', 0) > 20 and results.get('sharpe_ratio', 0) > 1:
            results['performance_rating'] = 'Excellent'
        elif results.get('total_return', 0) > 10 and results.get('sharpe_ratio', 0) > 0.5:
            results['performance_rating'] = 'Good'
        elif results.get('total_return', 0) > 0:
            results['performance_rating'] = 'Average'
        else:
            results['performance_rating'] = 'Poor'

        return results
