"""Frozen single-asset proxy for the Boyd strategy described in B's notes."""

import numpy as np
import pandas as pd


SETTINGS = {'initial_cash': 100000., 'risk_aversion': 3., 'risk_window': 60,
            'cost_aversion': 1., 'drawdown_stop': .10, 'cooldown': 5,
            'buy_cost': .0005, 'sell_cost': .001, 'trading_days': 252}


class BoydProxy:
    def __init__(self, labels, prices):
        assert labels.index.is_monotonic_increasing and labels.index.is_unique
        assert (labels.index < labels.target_start).all()
        assert (labels.target_start < labels.label_end).all()
        assert np.array_equal(labels.label_end.iloc[:-1], labels.target_start.iloc[1:])
        self.close = prices.loc[labels.index, 'close'].to_numpy()
        self.entry = prices.loc[labels.target_start, 'open'].to_numpy()
        self.exit = prices.loc[labels.label_end, 'open'].to_numpy()
        np.testing.assert_allclose(self.exit / self.entry - 1, labels.target, atol=1e-12)
        self.variance = prices.open.pct_change().rolling(SETTINGS['risk_window']).var(ddof=0).loc[labels.index].to_numpy()
        assert np.isfinite(self.variance).all()

    def score(self, predictions, buy_hold=False):
        predictions = np.asarray(predictions)
        assert predictions.shape == self.variance.shape and np.isfinite(predictions).all()
        nav, weights = self.simulate(predictions, buy_hold)
        daily = nav[1:] / nav[:-1] - 1
        middle = len(daily) // 2
        halves = nav[middle] / nav[0] - 1, nav[-1] / nav[middle] - 1
        mdd = np.max(1 - nav / np.maximum.accumulate(nav))
        annual = (nav[-1] / nav[0]) ** (SETTINGS['trading_days'] / len(daily)) - 1
        sharpe = daily.mean() / daily.std() * np.sqrt(SETTINGS['trading_days']) if daily.std() > 1e-12 else 0.
        return {'total_return': nav[-1]/nav[0]-1, 'annualized_return': annual, 'sharpe': sharpe,
                'max_drawdown': mdd, 'first_half': halves[0], 'second_half': halves[1],
                'passes': bool(mdd <= .25 and min(halves) >= -.05), 'average_position': weights.mean()}

    def simulate(self, predictions, buy_hold):
        config = SETTINGS
        cash, units, peak, cooldown = config['initial_cash'], 0., config['initial_cash'], 0
        nav, weights = [cash], []
        for signal, close, entry, exit_price, variance in zip(predictions, self.close, self.entry, self.exit, self.variance):
            close_nav = cash + units * close
            peak = max(peak, close_nav)
            current = units * close / close_nav
            if buy_hold:
                desired = 1.
            else:
                if cooldown == 0 and close_nav <= (1 - config['drawdown_stop']) * peak:
                    cooldown = config['cooldown']
                if cooldown:
                    desired = 0.
                    cooldown -= 1
                    if cooldown == 0:
                        peak = close_nav
                else:
                    risk = 2 * config['risk_aversion'] * max(variance, 1e-10)
                    buy = (signal - config['cost_aversion'] * config['buy_cost']) / risk
                    sell = (signal + config['cost_aversion'] * config['sell_cost']) / risk
                    desired = np.clip(max(buy, min(sell, current)), 0., 1.)
            # A close signal sets the weight; the subsequent open determines fills.
            assets = units * entry
            gross = assets + cash
            change = desired * gross - assets
            rate = config['buy_cost'] if change >= 0 else config['sell_cost']
            trade = change / (1 + np.copysign(desired * rate, change))
            cash -= trade + rate * abs(trade)
            units += trade / entry
            assert cash >= -1e-7 and units >= -1e-7
            nav.append(cash + units * exit_price)
            weights.append(desired)
        nav[-1] -= units * self.exit[-1] * config['sell_cost']
        return np.asarray(nav), np.asarray(weights)
