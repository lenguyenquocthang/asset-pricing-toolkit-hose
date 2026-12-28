# One-page summary

**Question.** How large is the one-day market risk of PDR, GEX and NKG, does VaR forecast it correctly out of sample, and does a binomial tree forecast prices better than a random walk?

**Data and method.** 306 daily closing prices, January 2023 – March 2024. VaR by historical simulation, normal and GARCH-t models, tested over 155 sessions. A binomial tree calibrated on 200 returns forecasts the next 105 sessions of NKG; rolling forecasts cover all three stocks.

**Finding 1.** The 99% VaR of each stock is about 6.9%, close to the 7% daily price limit. Diversification lowers portfolio VaR by 19.0% at the 90% level and by only 0.7% at 99%.

**Finding 2.** The 99% VaR understates the frequency of losses: the Kupiec test rejects 10 of 12 cases (3 stocks and the portfolio × 3 models). The 95% historical VaR is not rejected for any series.

**Finding 3.** A tree that uses average up and down moves understates volatility by 24%. A moment-matched tree gives 90% intervals that contain 88% – 94% of actual prices.

**Finding 4.** The tree does not forecast prices better than a random walk at 5, 10 or 20 sessions.

**Implication.** For stocks with price limits, a 95% VaR combined with multi-session floor-price scenarios is more informative than a 99% VaR. Binomial trees describe price uncertainty; they are not a source of trading signals.
