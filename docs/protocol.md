# When to sell volatility: protocol (written before the test was run)

Written 2026-12-14, after the unconditional hedging study (every month, 1990 onward) and before any
conditional rule was computed.

## Question
The delta-hedged short call earns the volatility risk premium most months and loses it in spikes.
Can a rule known on the day of the trade skip the months that lose, without giving up the premium?

## Trades
As in the hedging study: every 21 trading days, sell a 21-day at-the-money S&P 500 call at the VIX,
hedge daily at the VIX, measure profit at expiry in percent of spot. A skipped month earns 0.

## Rules (each uses only data known at the close of the trade date)
1. **Always**: sell every month (the reference).
2. **Contango**: sell only if VIX < VIX3M (the 3-month VIX), the usual calm-market term structure.
3. **Premium**: sell only if the VIX is above the S&P 500's realised volatility over the past 21 trading days.
4. **Both**: rules 2 and 3 together.

## Periods
VIX3M starts in July 2006. Design: trades started 2006-08 to 2015-12. Holdout: 2016-01 to the latest
expiry. The holdout is run once, after the choice below is written into code.

## Choice
Highest mean / standard deviation of monthly profit (skipped months count as 0) in the design period,
among rules whose worst month is no worse than Always's. Ties go to the lower-numbered rule.

## Report
For every rule and both periods: mean, standard deviation, mean/std x sqrt(12), share of months
traded, worst month, 5th percentile. Block-bootstrap p-value (6-month blocks) for the chosen rule's
mean/std gain over Always in the holdout.
