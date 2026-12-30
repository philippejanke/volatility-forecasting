# Does the rest of the market help forecast an industry's volatility?

GARCH, a standard volatility model, forecasts each asset using only information from its own past. I investigated whether it is beneficial to look at the rest of the market as well, by training a small 513-parameter neural network, shared by all industries, that corrects the GARCH volatility forecast using more detailed information about the asset's and the market's past. This works well.

To separate the effect of the additional data from the nonlinearities introduced by the network, I test these improvements individually. Both help, and a linear model with market data beats a neural network without it (so market data helps "more").

<img src="results/gain.png" width="560" alt="Average gain over GARCH: linear and neural corrections, with and without market data">

*Average gain over GARCH, 2000–2026, with 95% intervals.*

As my main metric I use QLIKE, $\log h + e^2/h$ (lower is better), where $h$ is the variance forecast and $e^2 = (r_t - \mu_t)^2$ is the next day's squared surprise, with $\mu_t$ the return predicted from the past.

With market data, the network beats GARCH in all 49 industries, by 0.024 on average. To paint a picture of the size of this improvement, it roughly corresponds to the difference between a perfect ("ground truth") volatility forecast and one that is 11% off each day.

One thing I found interesting is that while the results for individual industries are all promising, market data doesn't help every type of random portfolio. Long-only portfolios get better risk forecasts, dollar-neutral ones slightly worse ones. I found that this is mainly due to two errors canceling out: On the days when market data raises the volatility forecasts the most, the model without market data forecasts both volatilities and correlations too low. If you are long one industry and short another, too low a volatility implies too little risk, but too low a correlation implies too much risk, since the two positions hedge each other better than the model "thinks". Together, these effects roughly cancel and the forecast is relatively accurate. Because market data improves only the volatilities but not the correlations, the model with market data then expects too much risk. The [slides](slides/slides.pdf) illustrate this with a small example and mention what I would try next.

Please feel free to read the [slides](slides/slides.pdf) for more details about my chain of reasoning, the model, other results, and settings.

## How it works

I fit a GARCH model to each of the 49 industries and multiply the predicted volatility by $\exp f(\text{own history}, \text{market average})$, with $f$ the network. I start training at $f = 0$, which corresponds to just GARCH. Using DCC and a joint Student-t, I then model portfolio risk from these industries' volatilities.

I refit all models every January using only past data. To test for look-ahead bias, I temporarily change future returns and check that the forecasts are identical.

Initially, I tried having a flow-matching model generate all returns jointly. It beat DCC-GARCH with 5 industries but lost clearly with 49, so I decided to give the network the smaller job of merely correcting GARCH, which is usually already strong.

## Running it

```sh
pip install -r requirements.txt
pytest
python backtest.py --industries 12 --years 2020 2020
```

The last command runs one year of forecasting with 12 industries (quicker than my main test with 49). The returns are downloaded from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). If you want to read the code, I would recommend starting with `backtest.py` for the overall pipeline. `garch.py` has the GARCH and DCC models, and `correction.py` my learned correction network. `hedging.py` looks at hedged portfolios.

The full study takes about 10 hours on two CPU cores. It saves every finished year, so you can stop it and continue later:

```sh
for d in 5 12 30 49; do python backtest.py --industries $d; done
python compare.py
python hedging.py
python plot.py
```

If you have a Slurm cluster, `scripts/run.sbatch` runs the years in parallel.
