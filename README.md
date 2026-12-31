# Will this order line be cancelled?

**Built by Fahmy Waleed** · [LinkedIn](https://www.linkedin.com/in/fahmy-waleed/) · [GitHub](https://github.com/Fahm12)

Every wholesaler sees the same thing at the end of the month: a stack of invoices, and a smaller stack of cancellations that came back weeks later. The customer ordered it, it shipped, and then it came back. If you could rank the order lines by how likely they are to come back, the warehouse and the credit controller would know where to look first.

This trains that ranking on real invoices, and it measures the model against the two things it has to beat: the base rate, and the simple rule "this customer cancelled something before".

Demo: https://fahm12.github.io/order-cancellation-risk/

## The number

Two years of a UK online wholesaler's real invoices, 824,364 rows, 5,942 customers, December 2009 to December 2011. Order lines only, cancellations removed: **805,549 lines**, of which **2.61%** were later cancelled.

Trained on the 553,114 lines before 2011-06-01, tested on the 252,435 lines after it. The test period is later in time, not a random split, because a random split would let the model learn from the future.

| model | AUC | precision in the top 10% of lines |
| --- | --- | --- |
| base rate, no model | — | 2.3% |
| rule: customer cancelled before | 0.7496 | 6.3% |
| logistic regression, 16 features | 0.8262 | 11.4% |
| gradient boosting, same features | **0.8635** | **12.6%** |

So the top 10% of lines by score hold 12.6% cancellations against a 2.25% base rate in the same period: 5.6 times the base rate, and twice what the customer-history rule gets on its own.

## The same model under two splits

`split_compare.py` trains the logistic model twice on the same 805,549 lines, with the same features:

| split | AUC |
| --- | --- |
| random 70/30 | 0.8486 |
| everything before a date trains, everything after it tests | 0.8268 |

The gap is 0.0218, smaller than I expected. Two reasons it is small here, and both are worth knowing before trusting the size of a gap on other data: the features are all earlier-history counts, so a test row only ever sees rows before itself whichever split is used, and a cancellation labels a row for 90 days after it, so on a random split a test row can be labelled by an event that happened during the training period.

The time split is still the one quoted in this README, because a random split puts some test rows in the past relative to training rows, which cannot happen when the model is used.

## What the model sees

Only what is known when the line is taken:

- the line: quantity, unit price, line total, hour, weekday, month, weekend
- the invoice: how many lines, the total
- the customer before this order: earlier lines, earlier cancellations, cancellation rate, days since their first order, whether they are new
- the item before this order: how many times it sold, how often it was cancelled

Nothing after the line. `tests/test_pipeline.py` checks that a line's own outcome never appears in its own history features.

## What it is not

The label is simple and it costs something: a line counts as cancelled when the same customer cancels the same item within 90 days. If a customer orders the same item again later and cancels that later order, the earlier line is labelled cancelled too. Some positives are therefore not returns.

The model ranks lines. It is not a decision to refuse an order, and it says nothing about why a customer cancels.

## Run it

```bash
python -m src.fetch          # downloads the 45 MB workbook into data/raw/
python -m src.train          # prints the numbers above, writes docs/model.json
python -m pytest -q          # 6 tests
```

Data: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, used under its own terms. No customer data from my own work is in this repo.
