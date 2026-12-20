"""
Investment Goal Planner
Recommends asset allocation based on investment horizon and risk tolerance
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GoalPlanner:
    """Investment goal-based asset allocation advisor."""
    
    # Asset allocation templates (equity %, debt %, others %)
    ALLOCATION_TEMPLATES = {
        ('short_term', 'low'): {'equity': 30, 'debt': 60, 'cash': 10},
        ('short_term', 'medium'): {'equity': 40, 'debt': 50, 'cash': 10},
        ('short_term', 'high'): {'equity': 60, 'debt': 30, 'cash': 10},
        
        ('medium_term', 'low'): {'equity': 50, 'debt': 40, 'cash': 10},
        ('medium_term', 'medium'): {'equity': 60, 'debt': 35, 'cash': 5},
        ('medium_term', 'high'): {'equity': 75, 'debt': 20, 'cash': 5},
        
        ('long_term', 'low'): {'equity': 60, 'debt': 30, 'cash': 10},
        ('long_term', 'medium'): {'equity': 70, 'debt': 25, 'cash': 5},
        ('long_term', 'high'): {'equity': 80, 'debt': 15, 'cash': 5},
    }
    
    # Expected returns by asset class
    EXPECTED_RETURNS = {
        'equity': 0.12,      # 12% annual
        'debt': 0.07,        # 7% annual
        'cash': 0.06         # 6% annual
    }
    
    # Asset class volatility
    VOLATILITY = {
        'equity': 0.18,      # 18% annual
        'debt': 0.05,        # 5% annual
        'cash': 0.01         # 1% annual
    }
    
    def __init__(self, capital: float, investment_horizon: str, risk_tolerance: str):
        """
        Args:
            capital: Total investment capital (must be positive)
            investment_horizon: 'short_term' (0-2y), 'medium_term' (2-5y), 'long_term' (5y+)
            risk_tolerance: 'low', 'medium', 'high'
        """
        if capital is None or not np.isfinite(capital) or capital <= 0:
            raise ValueError("capital must be a positive finite number")
        self.capital = float(capital)
        self.horizon = (investment_horizon or 'medium_term').lower()
        self.risk = (risk_tolerance or 'medium').lower()

        # Validate inputs
        if self.horizon not in ['short_term', 'medium_term', 'long_term']:
            self.horizon = 'medium_term'
        if self.risk not in ['low', 'medium', 'high']:
            self.risk = 'medium'
    
    def get_allocation(self) -> Dict:
        """
        Get recommended asset allocation.
        
        Returns:
            {
                'allocation': dict with percentages,
                'amount_by_class': dict with rupee amounts,
                'rationale': str,
                'risk_level': str,
                'expected_metrics': dict
            }
        """
        template_key = (self.horizon, self.risk)
        allocation = self.ALLOCATION_TEMPLATES.get(template_key, self.ALLOCATION_TEMPLATES[('medium_term', 'medium')])
        
        # Calculate amounts
        amounts = {
            asset: (pct / 100) * self.capital
            for asset, pct in allocation.items()
        }
        
        # Calculate expected returns and volatility
        expected_return = sum(
            (allocation[asset] / 100) * self.EXPECTED_RETURNS[asset]
            for asset in allocation
        )
        
        expected_volatility = np.sqrt(sum(
            ((allocation[asset] / 100) ** 2) * (self.VOLATILITY[asset] ** 2)
            for asset in allocation
        ))
        
        rationale = self._generate_rationale()
        
        return {
            'allocation': allocation,
            'amount_by_class': {asset: round(amt, 0) for asset, amt in amounts.items()},
            'rationale': rationale,
            'risk_level': self._classify_risk_level(expected_volatility),
            'expected_metrics': {
                'annual_return': round(expected_return * 100, 2),
                'annual_volatility': round(expected_volatility * 100, 2),
                'expected_value_at_maturity': round(
                    self.capital * (1 + expected_return) ** self._get_years(), 0
                )
            },
            'rebalancing_frequency': self._get_rebalancing_frequency()
        }
    
    def plan_goal(self, goal_name: str, goal_amount: float, target_years: int) -> Dict:
        """
        Plan for a specific goal.
        
        Args:
            goal_name: Name of the goal (e.g., "House Purchase", "Retirement")
            goal_amount: Target amount needed
            target_years: Years to achieve goal (must be >= 1)
        """
        if target_years is None or target_years <= 0:
            raise ValueError("target_years must be greater than 0")
        if goal_amount is None or not np.isfinite(goal_amount) or goal_amount < 0:
            raise ValueError("goal_amount must be a non-negative finite number")

        allocation = self.get_allocation()
        expected_return = allocation['expected_metrics']['annual_return'] / 100
        expected_volatility = allocation['expected_metrics']['annual_volatility'] / 100

        # Calculate future value with current capital
        future_value = self.capital * (1 + expected_return) ** target_years
        gap = max(0.0, float(goal_amount) - future_value)

        # Calculate monthly SIP needed (FV of annuity)
        if gap > 0:
            monthly_rate = (1 + expected_return) ** (1 / 12) - 1
            months = target_years * 12
            monthly_sip = (
                gap / (((1 + monthly_rate) ** months - 1) / monthly_rate)
                if monthly_rate != 0
                else gap / months
            )
        else:
            monthly_sip = 0.0

        # Monte Carlo probability of reaching goal_amount using portfolio volatility
        success_prob = self._calculate_success_probability(
            expected_return=expected_return,
            goal_amount=float(goal_amount),
            monthly_sip=monthly_sip,
            years=int(target_years),
            expected_volatility=expected_volatility,
        )

        action_plan = self._generate_action_plan(goal_name, monthly_sip, int(target_years), allocation)

        return {
            'goal': goal_name,
            'target_amount': round(goal_amount, 0),
            'timeline_years': int(target_years),
            'current_capital': round(self.capital, 0),
            'expected_value': round(future_value, 0),
            'gap': round(gap, 0),
            'required_monthly_sip': round(monthly_sip, 0),
            'recommended_allocation': allocation['allocation'],
            'annual_return_expected': allocation['expected_metrics']['annual_return'],
            'annual_volatility_expected': allocation['expected_metrics']['annual_volatility'],
            'success_probability': round(success_prob * 100, 1),
            'action_plan': action_plan,
            'rebalancing_frequency': allocation['rebalancing_frequency']
        }
    
    def get_life_stage_plan(self, age: int) -> Dict:
        """
        Get allocation recommendation based on age (life stage).
        
        Args:
            age: Current age
        
        Returns:
            Age-appropriate allocation plan
        """
        if age < 25:
            horizon = 'long_term'
            risk = 'high'
            description = 'Aggressive Growth Phase'
        elif age < 35:
            horizon = 'long_term'
            risk = 'high'
            description = 'Wealth Building Phase'
        elif age < 45:
            horizon = 'medium_term'
            risk = 'medium'
            description = 'Balanced Accumulation Phase'
        elif age < 55:
            horizon = 'medium_term'
            risk = 'medium'
            description = 'Pre-Retirement Accumulation'
        else:
            horizon = 'short_term'
            risk = 'low'
            description = 'Preservation & Income Phase'
        
        # Temporarily adjust parameters safely with try/finally
        old_horizon = self.horizon
        old_risk = self.risk
        try:
            self.horizon = horizon
            self.risk = risk
            allocation = self.get_allocation()
        finally:
            self.horizon = old_horizon
            self.risk = old_risk
        
        return {
            'age': age,
            'life_stage': description,
            'recommended_horizon': horizon,
            'recommended_risk': risk,
            'allocation': allocation['allocation'],
            'rationale': f"At age {age}, you are in the {description}. "
                        f"A {risk} risk profile is appropriate for your time horizon.",
            'milestones': self._get_age_milestones(age)
        }
    
    def compare_scenarios(self) -> Dict:
        """
        Compare conservative, moderate, and aggressive allocation scenarios
        over the planner's configured horizon (with accurate horizon labels).
        """
        scenarios = {}
        horizon_years = self._get_years()

        for scenario_type, (horizon, risk) in [
            ('Conservative', ('short_term', 'low')),
            ('Moderate', ('medium_term', 'medium')),
            ('Aggressive', ('long_term', 'high'))
        ]:
            template_key = (horizon, risk)
            allocation = self.ALLOCATION_TEMPLATES.get(template_key)

            expected_return = sum(
                (allocation[asset] / 100) * self.EXPECTED_RETURNS[asset]
                for asset in allocation
            )

            expected_vol = np.sqrt(sum(
                ((allocation[asset] / 100) ** 2) * (self.VOLATILITY[asset] ** 2)
                for asset in allocation
            ))

            future_value = self.capital * (1 + expected_return) ** horizon_years
            value_5y = self.capital * (1 + expected_return) ** 5

            scenarios[scenario_type] = {
                'allocation': allocation,
                'expected_annual_return': round(expected_return * 100, 2),
                'expected_annual_volatility': round(expected_vol * 100, 2),
                'horizon_years': horizon_years,
                'expected_value': round(future_value, 0),
                'expected_value_in_5y': round(value_5y, 0),
                'profit': round(future_value - self.capital, 0)
            }

        return {
            'capital': round(self.capital, 0),
            'horizon_years': horizon_years,
            'scenarios': scenarios,
            'best_for_returns': 'Aggressive',
            'best_for_safety': 'Conservative',
            'recommended': 'Moderate' if self.risk == 'medium' else 'Aggressive' if self.risk == 'high' else 'Conservative'
        }
    
    def _get_years(self) -> int:
        """Get years based on investment horizon."""
        horizon_map = {
            'short_term': 2,
            'medium_term': 5,
            'long_term': 10
        }
        return horizon_map.get(self.horizon, 5)
    
    def _generate_rationale(self) -> str:
        """Generate rationale for allocation."""
        rationale_template = {
            ('short_term', 'low'): "Conservative allocation for short-term goals. Emphasis on capital preservation with moderate growth potential.",
            ('short_term', 'medium'): "Balanced allocation for short-term horizon. Moderate growth with acceptable volatility.",
            ('short_term', 'high'): "Aggressive short-term allocation for growth seekers. Higher risk for better returns.",
            
            ('medium_term', 'low'): "Low-risk medium-term allocation. Steady growth with capital safety priority.",
            ('medium_term', 'medium'): "Balanced medium-term allocation. Optimal risk-return trade-off.",
            ('medium_term', 'high'): "Aggressive medium-term allocation. Growth-oriented with acceptable volatility.",
            
            ('long_term', 'low'): "Conservative long-term allocation. Slow but steady wealth accumulation.",
            ('long_term', 'medium'): "Balanced long-term allocation. Recommended for most long-term investors.",
            ('long_term', 'high'): "Aggressive long-term allocation. Maximize wealth creation over extended period.",
        }
        
        key = (self.horizon, self.risk)
        return rationale_template.get(key, "Balanced allocation strategy.")
    
    def _classify_risk_level(self, volatility: float) -> str:
        """Classify risk level based on volatility."""
        if volatility < 0.05:
            return 'Very Low Risk'
        elif volatility < 0.08:
            return 'Low Risk'
        elif volatility < 0.12:
            return 'Medium Risk'
        elif volatility < 0.15:
            return 'High Risk'
        else:
            return 'Very High Risk'
    
    def _get_rebalancing_frequency(self) -> str:
        """Get recommended rebalancing frequency."""
        if self.risk == 'high':
            return 'Quarterly'
        elif self.risk == 'medium':
            return 'Semi-annually'
        else:
            return 'Annually'
    
    def _calculate_success_probability(
        self,
        expected_return: float,
        goal_amount: float,
        monthly_sip: float,
        years: int,
        expected_volatility: float = 0.12,
        n_simulations: int = 2000,
    ) -> float:
        """
        Estimate probability of reaching `goal_amount` via year-by-year Monte Carlo
        simulation using the portfolio's expected return and volatility.
        """
        if goal_amount <= 0:
            return 1.0
        if years <= 0:
            return 1.0 if self.capital >= goal_amount else 0.0

        rng = np.random.default_rng(42)
        annual_contrib = monthly_sip * 12.0
        vol = max(0.0, float(expected_volatility))

        # Vectorized year-by-year compounding (log-normal approximate return shock)
        # Drift adjustment (-0.5 * sigma^2) ensures E[exp(r)] = exp(expected_return)
        mu_log = np.log1p(expected_return) - 0.5 * (vol ** 2)
        annual_shocks = rng.normal(loc=mu_log, scale=vol, size=(n_simulations, years))
        annual_growth = np.exp(annual_shocks)

        wealth = np.full(n_simulations, self.capital, dtype=float)
        for yr in range(years):
            # Contribute steadily throughout the year (mid-year approximation)
            wealth = wealth * annual_growth[:, yr] + annual_contrib * np.sqrt(annual_growth[:, yr])

        return float(np.mean(wealth >= goal_amount))

    def _generate_action_plan(
        self,
        goal_name: str,
        monthly_sip: float,
        years: int,
        allocation: Dict = None,
    ) -> List[str]:
        """Generate action steps."""
        alloc = (allocation or self.get_allocation())['allocation']
        return [
            f"🎯 Goal: {goal_name}",
            f"💰 Monthly Investment (SIP): ₹{monthly_sip:,.0f}",
            f"⏱️ Investment Duration: {years} years",
            f"📊 Follow recommended allocation: {alloc}",
            f"📅 Rebalance your portfolio {self._get_rebalancing_frequency().lower()}",
            "⚠️ Monitor market conditions and adjust if needed",
            "✅ Track progress against goal quarterly"
        ]
    
    def _get_age_milestones(self, age: int) -> List[str]:
        """Get financial milestones for age group."""
        milestones = {
            'early_career': [
                "Build emergency fund (6-12 months expenses)",
                "Start retirement savings early",
                "Invest aggressively for growth",
                "Build health insurance coverage"
            ],
            'mid_career': [
                "Diversify investments across asset classes",
                "Plan for children's education",
                "Increase life insurance coverage",
                "Start tax planning strategies"
            ],
            'pre_retirement': [
                "Reduce equity exposure gradually",
                "Focus on stable income sources",
                "Plan retirement income streams",
                "Optimize tax-efficient withdrawals"
            ],
            'retirement': [
                "Shift to capital preservation",
                "Generate sustainable income",
                "Plan legacy and succession",
                "Consider healthcare costs"
            ]
        }
        
        if age < 30:
            stage = 'early_career'
        elif age < 45:
            stage = 'mid_career'
        elif age < 60:
            stage = 'pre_retirement'
        else:
            stage = 'retirement'
        
        return milestones.get(stage, [])
