# A TAIFEX futures backtest, checked on the exchange's own prices

This repository is the check of a backtest. The strategy trades futures of the Taiwan Futures Exchange (TAIFEX):
each day a model reads the state of the market, and each state has its set of futures positions. Three things were
done:

1. Each path that was found by which the backtest used information from days that had not happened yet is closed,
   and a test holds each one shut.
2. Each contract is priced on its own daily prices from the exchange's files. Before, every contract was a fixed
   multiple of the index.
3. The result is given as a range over 600 runs that differ only in three things nobody chose for a reason: the
   month the training data starts in, the random seeds of the model, and the day a run begins.

**What came out.** From January 2020 to December 2026 the strategy's Sharpe ratio lies between −0.39 and
0.77 across the 600 runs, with 0.13 in the middle, and it ends with a gain in
466 of them. The index future, simply held over the same days, has a Sharpe ratio of 0.91,
and none of the 600 runs ends ahead of it. The training start and seeds the strategy was first written with, begun on each of
10 neighbouring days, give between −0.26 and 0.15. The model is right about its own labels on 47.8% to
51.5% of days, where always giving the commoner answer would be right on 51.3%.

The day a run begins matters as much as the other two things. The rules write new positions every 10 to
18 trading days, so two runs of one variant that begin a day apart can decide on different days all the way
through. For 2020 the 60 variants have a middle Sharpe ratio between 1.06 and 1.58 when
begun on each of the 9 trading days from 3 January 2020 on. Begun on 2 January 2020 they have
0.05, and that run differs in a second way as well: the model's first prediction is for
3 January 2020, so it writes its first positions without one.

No claim is made here that the strategy earns anything. What the repository offers is the check itself: a way of
finding where a backtest sees the future, a small tested downloader for the exchange's public daily files, and a
backtest whose every day of equity can be rebuilt from its list of trades.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/equity-dark.png">
  <img alt="What NT$1 became between January 2020 and December 2026: a grey band for the 600 runs, which end between 0.34 and 2.28, with the middle half of them darker and, as a thin line, their middle day by day, which is no one run and ends at 1.15; the contest's own variant begun on the first day, which ends at 0.56; and the index future held and rolled, which ends at 3.94." src="results/equity.png" width="880">
</picture>

## Where the strategy came from

In June 2026 this was a strategy for a paper-trading contest on the exchange. A note in its code records a lowest
Sharpe ratio of 1.16 across the periods its backtest was tried on. Below, "the contest's own settings" are the
training start and seeds it was written with, and "the contest version" is its code as it was then.

## Results

All figures are from `python -m taifex_backtest.study`, on the exchange's files from 2 January 2013 to 29 December 2026. The
tables below are copied from `results/tables.md`, which that command writes, and a test fails if they differ.

A **variant** is a month the training data starts in with a set of seeds for the model: 60 of them. The first is
the contest's own, training data from January 2015 and seeds 42, 123 and 7; the others start the training data one
to five months earlier, which moves every six-month retraining of the model by as many months, or use other seeds,
or both. (Each set of seeds has a fourth number as well, for the model's decision tree. On these files it changes
none of the model's answers, so it is not one of the things varied.) In every variant the model's first prediction
is for the same day, 3 January 2020. Every variant is run over every period 10 times: begun on the
period's first trading day and on each of the 9 trading days after it. That makes 600 **runs** a
period. They are not always 600 different runs: two variants whose models lead the rules to the same decisions
over a period make the same run of it, and in some periods, the shortest above all, most of the 600 are such
copies (the last column of the table under [All 600 runs](#all-600-runs)).

### The contest's own settings

<!-- contest settings -->
| Period | Trading days | Sharpe: lowest / middle / highest of 10 first days | Return: lowest / middle / highest | Deepest drawdown | With a gain | Index future, held and rolled: return | Its Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018-19 | 489 | -0.25 / 0.07 / 0.48 | -1.3% / +3.4% / +9.3% | -10.1% | 9 of 10 | +23.8% | 0.75 |
| 2020 | 245 | 0.00 / 1.15 / 1.65 | -0.1% / +17.4% / +29.5% | -21.4% | 9 of 10 | +32.6% | 1.29 |
| 2021 | 244 | -1.11 / 1.36 / 1.52 | -15.3% / +20.8% / +22.5% | -23.1% | 9 of 10 | +29.4% | 1.47 |
| 2022 | 246 | -0.85 / 0.44 / 1.21 | -11.9% / +6.5% / +18.1% | -22.4% | 8 of 10 | -17.4% | -0.94 |
| 2023 | 239 | -0.07 / 0.16 / 0.45 | +0.4% / +2.4% / +5.3% | -12.4% | 10 of 10 | +28.5% | 2.00 |
| 2024-25 | 485 | -0.52 / 0.27 / 0.47 | -25.5% / +9.5% / +18.4% | -59.6% | 8 of 10 | +65.1% | 1.15 |
| 2026 to 25 Jun | 113 | -0.70 / -0.28 / 0.20 | -16.5% / -9.8% / -0.9% | -34.3% | 0 of 10 | +53.9% | 3.19 |
| since 26 Jun 2026 | 126 | -1.32 / 0.44 / 1.24 | -26.3% / +5.5% / +22.7% | -31.7% | 6 of 10 | -14.1% | -0.55 |
| 2020 to the end | 1698 | -0.26 / -0.26 / 0.15 | -44.7% / -44.4% / +16.1% | -65.0% | 2 of 10 | +293.7% | 0.91 |

- Each row is 10 runs: the contest's training start and seeds, begun on each of the period's first 10
  trading days. **Trading days** and the index future's two figures are those of a run begun on the first of them.
- **Sharpe** is the mean daily return above a yearly rate of 1.5%, over the standard deviation of daily returns,
  times the square root of 252. The rows in `results/variants.csv` keep both Sharpe ratios at full precision.
  The tables round them to two decimal places.
- **Return** uses NT$2,000,000 of starting capital for each period.
  **Deepest drawdown** is the largest fall from a high in any of the 10 runs.
- **Index future, held and rolled** is the large index future (TX), nearest month, carried from month to month with
  no cost counted for the carrying: what simply holding the market would have made over the same days.
- **2020, 2022 and 2024-25** are the three periods the contest's settings were chosen on, so they are not a test of
  those settings. (One round of that tuning also ranked the model's settings over 2018-19.)
- **2021, 2023 and 2026 to 25 June** are not in the contest's tuning scripts. Nor is **since 26 Jun 2026**, the days
  after the contest version was committed, of which there are only 126.
- **2018-19** lies before the model's first prediction. It shows the rules alone, with the model's probability at
  one half.
- **2020 to the end** runs from the first trading day of 2020, one day before the model's first prediction, to the
  last day of the data.

### All 600 runs

<!-- all runs -->
| Period | Sharpe: lowest / middle / highest of 600 runs | Return: lowest / middle / highest | With a gain | Ahead of the index future | Runs among the 600 that differ from one another |
|---|---:|---:|---:|---:|---:|
| 2018-19 | -0.25 / 0.07 / 0.48 | -1.3% / +3.4% / +9.3% | 540 of 600 | 0 of 600 | 10 |
| 2020 | -0.78 / 1.35 / 2.01 | -11.1% / +22.1% / +34.6% | 579 of 600 | 9 of 600 | 303 |
| 2021 | -1.16 / -0.08 / 1.93 | -19.0% / -1.3% / +31.8% | 297 of 600 | 4 of 600 | 397 |
| 2022 | -1.48 / 0.23 / 1.32 | -18.4% / +3.7% / +19.7% | 418 of 600 | 595 of 600 | 264 |
| 2023 | -1.38 / 0.26 / 1.40 | -10.1% / +3.3% / +12.7% | 551 of 600 | 0 of 600 | 411 |
| 2024-25 | -0.58 / 0.26 / 1.39 | -29.8% / +9.6% / +57.7% | 418 of 600 | 0 of 600 | 537 |
| 2026 to 25 Jun | -0.70 / 0.04 / 0.54 | -16.5% / -4.9% / +7.1% | 42 of 600 | 0 of 600 | 106 |
| since 26 Jun 2026 | -1.96 / 0.02 / 1.49 | -39.4% / -3.0% / +27.5% | 282 of 600 | 426 of 600 | 141 |
| 2020 to the end | -0.39 / 0.13 / 0.77 | -66.0% / +15.0% / +127.9% | 466 of 600 | 0 of 600 | 600 |

**Ahead of the index future** counts the runs that end with more than the index future made over the same days.

**Runs that differ from one another** counts a run once however many variants made it: two rows equal in every
figure are one run. The other columns count rows. In 2018-19, before the model's first prediction, the 60 variants
are one run from each first day, 10 in all. In 2026 to 25 June there are 106 different
runs and since 26 June 2026 141, so "with a gain" in those rows counts some runs many times over.

### The day a run begins

<!-- by first day: 2020 -->
| 2020: the run begins on | Sharpe: lowest / middle / highest of 60 variants | With a gain | Ahead of the index future |
|---|---:|---:|---:|
| 2020-01-02 | -0.78 / 0.05 / 0.30 | 39 of 60 | 0 of 60 |
| 2020-01-03 | 0.43 / 1.35 / 1.76 | 60 of 60 | 0 of 60 |
| 2020-01-06 | 0.45 / 1.37 / 1.78 | 60 of 60 | 0 of 60 |
| 2020-01-07 | 1.09 / 1.53 / 2.01 | 60 of 60 | 0 of 60 |
| 2020-01-08 | 0.89 / 1.06 / 1.42 | 60 of 60 | 0 of 60 |
| 2020-01-09 | 0.54 / 1.14 / 1.55 | 60 of 60 | 0 of 60 |
| 2020-01-10 | 0.83 / 1.58 / 1.84 | 60 of 60 | 8 of 60 |
| 2020-01-13 | 0.88 / 1.43 / 1.86 | 60 of 60 | 0 of 60 |
| 2020-01-14 | 1.02 / 1.45 / 1.94 | 60 of 60 | 1 of 60 |
| 2020-01-15 | 1.02 / 1.46 / 1.95 | 60 of 60 | 0 of 60 |

<!-- by first day: 2020 to the end -->
| 2020 to the end: the run begins on | Sharpe: lowest / middle / highest of 60 variants | With a gain | Ahead of the index future |
|---|---:|---:|---:|
| 2020-01-02 | -0.39 / 0.04 / 0.53 | 29 of 60 | 0 of 60 |
| 2020-01-03 | -0.26 / 0.13 / 0.67 | 46 of 60 | 0 of 60 |
| 2020-01-06 | -0.26 / 0.13 / 0.67 | 46 of 60 | 0 of 60 |
| 2020-01-07 | -0.26 / 0.17 / 0.69 | 51 of 60 | 0 of 60 |
| 2020-01-08 | -0.08 / 0.13 / 0.55 | 51 of 60 | 0 of 60 |
| 2020-01-09 | -0.26 / 0.13 / 0.56 | 43 of 60 | 0 of 60 |
| 2020-01-10 | -0.15 / 0.20 / 0.77 | 53 of 60 | 0 of 60 |
| 2020-01-13 | -0.26 / 0.13 / 0.68 | 43 of 60 | 0 of 60 |
| 2020-01-14 | -0.26 / 0.16 / 0.72 | 52 of 60 | 0 of 60 |
| 2020-01-15 | -0.26 / 0.16 / 0.69 | 52 of 60 | 0 of 60 |

A run writes its first positions at the close of its first day and its next ones 10 to 18 trading
days later, and so on: two runs of one variant that begin a day apart can decide on different days all the way
through. The model's first prediction is for 3 January 2020, so a run begun on 2 January 2020 writes its first
positions without one, the same in every variant.

Each of the three things, varied alone with the other two as the contest had them:

<!-- one thing alone -->
| 2020 to the end: what is varied, the other two as the contest had them | Runs | Sharpe: lowest / highest |
|---|---:|---:|
| The seeds of the model | 10 | -0.24 / 0.20 |
| The month the training data starts in | 6 | -0.24 / 0.27 |
| The day the run begins | 10 | -0.26 / 0.15 |

One run says little about a strategy whose figure moves this far with any of the three.

### One day's label

On 5 November 2019 the index future settled at a price, and ten trading days later at exactly the same price. A day's label asks whether the index is up over the next 10 and the next 42 trading days, and unchanged counts as not up. Counting it as up instead changes the label of that one day, out of the 2,879 days the contest's own variant has a label for, and nothing else.

<!-- one label -->
| Period | Sharpe as labelled: lowest / middle / highest | With the label turned | Runs that come out differently | The one that moves most: return |
|---|---:|---:|---:|---:|
| 2018-19 | -0.25 / 0.07 / 0.48 | -0.25 / 0.07 / 0.48 | 0 of 600 | none moves |
| 2020 | -0.78 / 1.35 / 2.01 | -0.70 / 1.34 / 2.01 | 265 of 600 | +17.4% to -0.6% |
| 2021 | -1.16 / -0.08 / 1.93 | -1.16 / -0.02 / 2.01 | 362 of 600 | +24.7% to -16.8% |
| 2022 | -1.48 / 0.23 / 1.32 | -1.48 / 0.24 / 1.31 | 215 of 600 | +12.3% to -17.6% |
| 2023 | -1.38 / 0.26 / 1.40 | -0.95 / 0.26 / 1.46 | 421 of 600 | -10.1% to +6.7% |
| 2024-25 | -0.58 / 0.26 / 1.39 | -0.63 / 0.24 / 1.37 | 412 of 600 | +53.9% to -14.2% |
| 2026 to 25 Jun | -0.70 / 0.04 / 0.54 | -0.70 / 0.04 / 0.38 | 150 of 600 | -1.2% to -15.9% |
| since 26 Jun 2026 | -1.96 / 0.02 / 1.49 | -1.96 / 0.02 / 1.49 | 120 of 600 | +8.1% to -19.2% |
| 2020 to the end | -0.39 / 0.13 / 0.77 | -0.35 / 0.13 / 0.82 | 594 of 600 | -38.9% to +91.4% |

With that label turned, 594 of the 600 runs come out differently over 2020 to the end. The one that moves most (training data from September 2014, seeds 42, 123 and 7, begun on 2 January 2020) goes from a return of −38.9% to +91.4%. A figure that the label of one day can move this far is one more reason this repository gives ranges and not single runs.

### One thing put back at a time

The same 600 runs, each made three more ways. Each way puts one thing back to how the contest's backtest had it.
The cells are Sharpe ratios: lowest / middle / highest of the 600.

<!-- one thing put back at a time -->
| Period | The study | Every contract a multiple of the index | No gap before prediction | Two inputs at zero |
|---|---:|---:|---:|---:|
| 2018-19 | -0.25 / 0.07 / 0.48 | 0.51 / 0.64 / 0.75 | -0.25 / 0.07 / 0.48 | -0.25 / 0.07 / 0.48 |
| 2020 | -0.78 / 1.35 / 2.01 | 0.28 / 1.60 / 2.46 | -0.24 / 1.33 / 2.28 | -0.26 / 1.37 / 1.98 |
| 2021 | -1.16 / -0.08 / 1.93 | -1.79 / -0.29 / 1.21 | -1.58 / 0.12 / 2.23 | -1.37 / 0.09 / 1.94 |
| 2022 | -1.48 / 0.23 / 1.32 | -2.02 / -0.17 / 1.04 | -1.39 / 0.22 / 1.32 | -1.57 / 0.12 / 1.30 |
| 2023 | -1.38 / 0.26 / 1.40 | -0.59 / 1.08 / 2.05 | -1.81 / 0.26 / 1.43 | -1.13 / 0.30 / 1.49 |
| 2024-25 | -0.58 / 0.26 / 1.39 | -0.55 / 0.77 / 1.01 | -0.65 / 0.15 / 1.01 | -0.68 / 0.18 / 1.12 |
| 2026 to 25 Jun | -0.70 / 0.04 / 0.54 | 0.20 / 2.41 / 2.66 | -0.70 / 0.13 / 1.04 | -0.88 / 0.71 / 1.03 |
| since 26 Jun 2026 | -1.96 / 0.02 / 1.49 | -1.78 / 0.35 / 1.73 | -2.87 / -0.19 / 1.74 | -1.78 / -0.94 / 0.19 |
| 2020 to the end | -0.39 / 0.13 / 0.77 | -0.11 / 0.68 / 1.05 | -0.29 / 0.21 / 0.84 | -0.30 / 0.32 / 0.63 |

- **Every contract a multiple of the index.** The model and the rules are untouched. Every other contract is priced
  as a fixed multiple of the large index future from the run's first day on: its level that day, and after it the
  index future's moves and its changes of contract month. The middle Sharpe ratio of the whole stretch
  rises from 0.13 to 0.68, and of 2020 rises from 1.35 to 1.60. The gold leg is always long and the sector leg mostly
  so, and priced this way they gain whenever the index does.
- **No gap before prediction.** A day's label looks 42 trading days ahead. Without a gap of 42 days between the last
  day trained on and the first day predicted, the model is trained on labels made from the very days it is about to
  predict. The middle of the whole stretch rises from 0.13 to 0.21.
- **Two inputs at zero.** The contest version had no source for the model's put/call ratio or its spread between
  contract months, so both were zero (more on this below). With them at zero the middle of the whole stretch is
  0.32; fed, it is 0.13.

### The model against its own labels

<!-- model -->
| Run | Days scored | Right about the label: lowest / middle / highest | Always giving the commoner answer would be right | AUC: lowest / middle / highest |
|---|---:|---:|---:|---:|
| The study | 1655 | 47.8% / 49.1% / 51.5% | 51.3% | 0.48 / 0.50 / 0.52 |
| No gap before prediction | 1655 | 48.9% / 50.9% / 52.8% | 51.3% | 0.50 / 0.51 / 0.53 |
| Two inputs at zero | 1655 | 47.6% / 48.7% / 50.8% | 51.3% | 0.48 / 0.50 / 0.51 |

A day's label is "up" when the index is higher both 10 and 42 trading days later. The model is scored on the
1,655 days from 3 January 2020 to 29 October 2026 that have both a prediction and a complete label. AUC is the
chance that a day which turned out "up" had been given a higher probability than a day which did not; 0.5 is what no
information gives. Across the 60 variants it runs from 0.48 to 0.52. (The probability the rules read is
the model's, smoothed over about three days.)

## What the contest version did, and what changed

The contest gave NT$2,000,000 of paper capital and asked for at least six of ten product categories and at least 28
trading days. Each day the model gives the probability that the day's label will be "up". From that probability, the
200-day average, volatility and the 21-day return, the day is called TRENDING, VOLATILE, QUIET or CRASH, and each of
the four has its positions.

### Where the backtest saw the future

One test finds these: run the backtest twice, the second time with every price after some day replaced by a
different future, and compare everything decided up to that day. On the contest version the probability the model
gave for that day itself moved.

| | In the contest version | Now |
|---|---|---|
| 1 | The model was trained on every day before each six-month test window. A label looks 42 trading days ahead, so the last 42 of those days carried labels made from returns inside the window. | Training ends 42 trading days before the window opens. |
| 2 | The last 42 days of the data have no complete label. They were labelled "not up". | They have no label, and are not trained on or scored. |
| 3 | The volatility level that separates QUIET from VOLATILE was one number, taken from the last year of the data and used for every earlier day. | Each day has its own level, from the 252 days up to it. |
| 4 | The first days, where the 200-day average does not exist yet, were filled backwards from later days. | They are dropped. |
| 5 | An order was filled at the same closing price that had decided it. | It is filled at the next day's opening price, one tick worse. |

The data and the output behind the note's 1.16 were not kept with the code, so that figure cannot be made again.

Two more were found later, by cutting the files off at a day instead of changing what comes after it, and are
closed as well. A model was given to the last day of files that end before the model's first window opens, where
longer files give that day none. And "the contract month after the one held" was read from what the file went on to
list, which for some days until 2018 is not the same month in a file that ends that day as in one that runs on.

A third was found after that, in the day the model's first window opens. The contest's code put it on the last
trading day on or before the date five years after the first day with inputs, which for a date on a Sunday is
usually the Friday before. That it is that Friday can only be known once a later day is in the files (the exchange
was open on eleven Saturdays between 2013 and 2018). So, after the first of the two corrections above, files that
ended on the Friday gave it no model, and files one trading day longer gave it one. The window now opens on the
date itself, on the Friday before when the date is a Saturday or Sunday, or, when the exchange is shut that day, on
the first trading day after it. It never opens before 500 days with inputs are in; five years hold about 1,225
trading days, so that floor is not reached here. Each of these can be told on the day. For the six training starts
used here it is the day it was, and no row of the results changed.

### Prices, and which legs can be priced

Every contract was priced as a fixed multiple of the index: gold at 0.1 of it, the US dollar at 0.0016, and so on. A
position in gold or in dollars was then a second position in the index. The code had a switch for giving those
contracts price series of their own, and it was off: its comment says the signals, which are made from the index,
did not line up with those contracts' own moves.

Here each contract runs on its own opening and settlement prices from the exchange's daily file, which decides what
can be kept:

| Leg in the contest version | Here |
|---|---|
| Index futures | Kept: the mini contract, MTX. |
| Gold futures, as "GDF, NT$ per gram, 10 grams" | Kept as TGF, the NT dollar gold future, quoted per 3.75 grams. GDF is the US dollar contract, quoted per troy ounce. |
| "Mid-Cap 100 futures", code XIF | Kept under its own name. XIF is the future on the sub-index of stocks outside finance and electronics. A Mid-Cap 100 future exists (M1F); it first traded on 9 December 2024. |
| Index options: "sell a strangle", "buy puts" | Left out. They were one signed number of a contract with no strike, no expiry and no premium, valued as a straight line in the index. |
| USD/TWD futures, code UDF | Left out. The exchange lists no USD/TWD future; UDF is its future on the Dow Jones index. |
| A "generic stock future" | Left out. It is not a contract, and a real single-stock future needs the adjustments the exchange makes at each dividend. |

With three legs the contest's six-category rule is no longer met. This is a study of the method, not an entry.

### The model's inputs

The model has thirteen inputs. Three of them had no source in the contest version: the spread between contract
months was never passed to the model, and the put/call ratio and the net position of institutions were read from
files its fetcher could not build, because the service it called gives the latest day only. An input without a
source is zero on every day. Gold and the US dollar came from Yahoo.

Here twelve inputs are made from the exchange's own files (the table under [The data](#the-data)). The thirteenth,
the net position of institutions, the exchange serves for the last three years only, so it stays at zero. Three
rules read it: it is 15% of the conviction that sizes the positions; in a TRENDING market it adds to the strength of
the index leg; and in a VOLATILE market the index leg is long when the input is above 0.5 and short otherwise. With
the input at zero the first two add nothing and the third is always short.

## How the backtest works

One trading day, in this order:

1. On the first day of a new contract month, what is carried over is sold in the old month and bought in the new,
   at yesterday's settlement prices and a tick worse on each side.
2. Orders written at yesterday's close are filled at today's opening price, one tick worse. An order whose
   contract does not trade at today's open waits for the next opening price there is.
3. Positions are marked at today's settlement price.
4. With what is known at today's close, the state of the market is read. New target positions are written for
   tomorrow's open no sooner than 10 trading days after the last ones, and then as soon as 18 days
   have passed, the state changes that day, or the account stands 4% below its high. (A change of state
   during the wait is not acted on when the wait ends.) If the account has fallen 8% from its high (more when
   volatility is high, up to 16%), everything is sold at tomorrow's open. The high is the highest value
   since the run began or since the last such sale. (After such a sale the day of the sale counts as the first
   day of the wait, so the next positions can come one trading day sooner than after any others.)

Every trade, a carry's two included, pays a fee of NT$20 a contract and the exchange's transaction tax.

**One series per contract.** A futures contract expires, so a position is carried from one contract month into the
next. Which month is held on a day follows a rule that is known beforehand: an index future is held until the day
before its last trading day, which is the first trading day on or after the third Wednesday; the gold future is
held until the last trading day before the 20th, because its last trading day (between the 22nd and the 30th)
depends on the holidays of Taipei and of London, which the files do not carry. Two series are made from the months
held, because one cannot do both jobs:

- for returns and what is built on them (the model's inputs, volatility), the prices of each new month are
  multiplied by the ratio between the old month and the new on the day of the change, so that a day's percentage
  change is that of the contract held;
- for profit and loss, the difference between the two is added instead, so that a day's change in points, times
  what a point is worth, is the money made or lost.

Both run forward from the first day, so the value on a day is made from that day and the days before it. Contract
value, tax and margin are taken from the real price of the month held.

Three tests hold this together. One rebuilds every day's equity from the list of trades and the prices and
compares it with the backtest's own figure, to a thousandth of a dollar. One changes the future of every series,
and the levels later contract months trade at, and requires everything up to that day to stay as it was, digit for
digit: every input of the model, every probability, the line between a quiet market and a volatile one, and
everything decided and booked, the day's own decision included. One cuts the files off at a day, as they would
have been downloaded on it, early days, first days of a contract month and the day the model's first window opens
among them, and requires the same.

**The contracts.**

| Contract | One point is worth | Tick | Tax on each trade | Margin, as a share of contract value | Held until |
|---|---|---|---|---|---|
| MTX, mini index future | NT$50 | 1 | 0.002% | 7.70% | the day before its last trading day |
| TGF, NT dollar gold future | NT$100; NT$10 from 6 July 2026 | 0.5 | 0.00025% | 13.46% | the last trading day before the 20th |
| XIF, sub-index future | NT$100; NT$10 from 6 July 2026 | 1 | 0.002% | 6.22% | the day before its last trading day |

The exchange sets margin as an amount in NT$ and revises it as prices move. A backtest over many years cannot use
today's amount for a day in 2015, so each margin here is the share the exchange's amount was of the contract's value
on the day its table was last changed (12 August 2026 for the index contracts, 6 July 2026 for gold). On 6 July 2026
the exchange cut TGF and XIF to a tenth of their size. A position held over that date becomes ten times as many
contracts, as the exchange converted them, and an order waiting over it too. No position may take more than
25% of the account's value that day in margin, and all together no more than 75%.

## The data

Nothing from the exchange is in this repository: its terms do not allow its data to be passed on. What is here is a
downloader for its public files, which asks for one contract and one month at a time and waits between requests:

```
python -m taifex_backtest.data.daily TX MTX TGF XIF put_call usdtwd --from 2013-01 --to 2026-12 --folder data_cache
```

That is about a thousand small requests and takes some 45 minutes. The files are kept exactly as served, in
`data_cache/raw/<code>/<YYYY-MM>.csv`, which git ignores. A month already there is not asked for again, unless its
file was fetched before the month was over.

| File | What is read from it |
|---|---|
| The daily futures file, per contract | Opening price, settlement price and volume of every contract month, day session |
| `put_call` | Puts traded over calls traded, all index options together |
| `usdtwd` | The exchange's daily reference rate: NT dollars for one US dollar |

## What this does not show

- **Whether the trades could be had at these prices.** TGF and XIF are thin markets. From 2020 until they were cut
  to a tenth of their size on 6 July 2026, the month held traded 131 and 106 contracts in a middle
  day; since then 196 and 313 of the smaller contracts, which is 19.6
  and 31.3 of the old size; MTX trades 141,144. An
  order is assumed filled at the day's opening price, one tick worse; the largest in any run was 16% of that
  day's trading in TGF and 33% in XIF. A position carried into a new contract month is booked at the
  settlement prices of the day before, when the new month may hardly have traded yet: the largest such carry was
  50% of what the new month traded that day, and 1,546 of the 56,251 carries in
  those two contracts were more than a quarter of it.
- **The settings are the contest's.** They were chosen by trying values on 2020, 2022 and 2024-25. The other periods
  were not used for that, but they are few and the same rules were looked at over the years beside them.
- **The 600 runs share one history.** They show how much of a figure is the placing of the retraining, the
  seeds and the first day. They are not 600 independent tries, and their range is not a confidence interval. In
  some periods, the shortest above all, they are not 600 different runs either (the table under
  [All 600 runs](#all-600-runs)).
- **Margin is a share, not the exchange's amount of the day.** The exchange raised and lowered its margins over these
  years; the share used here is that of one day in 2026. No margin call is modelled: the stop is the only thing
  that closes positions, although the value of the contracts held can be several times the account's.
- **Positions are counted in contracts.** The rules say "two contracts", not "so much value". Since 6 July 2026 the
  gold and sector legs therefore weigh a tenth of what they did, and with the index above 40,000 one mini index
  contract is worth more than the NT$2,000,000 the account starts with.
- **Daily prices only.** The stop is checked at the close and acted on at the next open. Nothing happens during a
  day, and the exchange's daily price limits are not modelled: an order is filled at the open whatever the open is.
- **A sale on the first day of a new contract month** is priced at that day's open, which the series takes from
  the new month. The old month's own move from the settlement before to its open is taken to be the same.
- **No interest** is counted on cash that is not posted as margin, while the Sharpe ratio takes 1.5% a year off
  every return, the index future's included. The fee of NT$20 a contract is an assumption: brokers differ.
- **The index future's figures count no cost** for carrying it from month to month. The strategy's do.

## Run it

```
pip install -r requirements.txt
python -m pytest                          # the tests use invented prices and fetch nothing

python -m taifex_backtest.data.daily TX MTX TGF XIF put_call usdtwd --from 2013-01 --to 2026-12 --folder data_cache
python -m taifex_backtest.study --quick   # the contest's own settings: under half a minute, prints the first table
python -m taifex_backtest.study           # everything: about a quarter of an hour in eight processes, writes results/
python -m taifex_backtest.study --tables  # the tables and the chart again from what is in results/: runs nothing
```

The 190 tests took about seven minutes on a Mac with Python 3.13. The first public version took about
four minutes locally and 11 to 12 minutes per job on GitHub Actions (Python 3.11 and 3.13).

`--until 2026-12-29` ends the data on the day these results end on, so that they can be made again after
later months have been downloaded. The study sets variants of the model side by side from the model's first
prediction on (3 January 2020), so it needs data that reach that day. With an earlier `--until` it stops once
the files are read, before any run is made and before anything is written, and says what it needs; `--quick`
stops the same way, though it runs one variant only.

`--until` takes a calendar date written as YYYY-MM-DD. Every period ends by the last trading day available
on or before that date. A run needs at least two trading days, so a short period may have fewer than ten
starting days. The count in each row shows how many runs contributed.

`--workers 1` runs everything in one process and gives the same figures.

Python 3.11 or later. On one machine a second run gives the same figures, and files downloaded later give the same
run for every day the earlier files covered. On another machine, or with other versions of the libraries, the model
can be trained a little differently: its seeds fix the random draws only for one build. Given how far one day's
label moves a run (above), such a run can differ in more than its last digits.

## Layout

```
taifex_backtest/
  data/daily.py          the exchange's files: fetch, read, one continuous series per contract
  data/contracts.py      what a point is worth, tick, tax and margin per contract, with sources
  data/features.py       the model's thirteen inputs
  strategy/regime.py     the walk-forward model and the four states of the market
  strategy/signals.py    the positions each state asks for
  strategy/optimizer.py  fitting them to the margin allowed
  strategy/risk.py       the limits a set of positions has to keep
  backtest/engine.py     the day-by-day simulation
  backtest/portfolio.py  positions, profit and loss, margin
  backtest/evaluate.py   Sharpe ratio and drawdown
  study.py               the 60 variants, the first days and the five ways
  report.py              the tables and the chart, laid out from the study's figures
results/                 what the study wrote: figures only, no exchange data
tests/                   the tests, and the invented prices they run on
```

## Licence

MIT. By PARVAUX, National Chengchi University. Nothing here is advice to trade.
