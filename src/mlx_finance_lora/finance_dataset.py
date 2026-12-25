"""Builds a self-contained financial instruction dataset.

No network required. Two sources are combined:

1. Curated concept Q&A - hand-written, checked definitions of core finance,
   accounting and markets concepts.
2. Templated numeric problems - financial ratios computed from deterministic
   pseudo-random inputs, so every answer is arithmetically correct.

The result is a list of {"instruction", "output"} dicts.
"""

from __future__ import annotations

import random

# --------------------------------------------------------------------------- #
# 1. Curated concept Q&A
# --------------------------------------------------------------------------- #
CONCEPTS: list[tuple[str, str]] = [
    (
        "What is EBITDA?",
        "EBITDA stands for Earnings Before Interest, Taxes, Depreciation and "
        "Amortisation. It approximates a company's operating cash generation by "
        "stripping out financing decisions (interest), tax regimes and non-cash "
        "charges (depreciation and amortisation), making operating performance "
        "easier to compare across companies.",
    ),
    (
        "What is the difference between a stock and a bond?",
        "A stock is an ownership stake in a company that gives the holder a claim "
        "on residual profits and, usually, voting rights. A bond is a loan to an "
        "issuer that pays a defined coupon and returns principal at maturity. "
        "Bondholders rank ahead of shareholders if the issuer is wound up.",
    ),
    (
        "What does the P/E ratio tell you?",
        "The price-to-earnings (P/E) ratio divides a company's share price by its "
        "earnings per share. It shows how much investors pay for each unit of "
        "earnings; a higher P/E implies higher growth expectations or lower "
        "perceived risk, but says nothing on its own about whether a stock is "
        "cheap or expensive without a peer or historical comparison.",
    ),
    (
        "What is diversification?",
        "Diversification is spreading investments across assets whose returns are "
        "not perfectly correlated, so that losses in one holding are offset by "
        "others. It reduces unsystematic (company-specific) risk without "
        "necessarily lowering expected return, but cannot remove systematic "
        "(market-wide) risk.",
    ),
    (
        "What is liquidity?",
        "Liquidity is how quickly and cheaply an asset can be converted into cash "
        "without moving its price. Cash is the most liquid asset; property and "
        "private equity are illiquid because selling them takes time and often a "
        "price concession.",
    ),
    (
        "What is compound interest?",
        "Compound interest is interest earned on both the original principal and "
        "on previously accumulated interest. Because interest itself earns "
        "interest, a balance grows exponentially over time rather than linearly, "
        "which is why long investment horizons matter so much.",
    ),
    (
        "What is inflation?",
        "Inflation is a sustained rise in the general price level, which erodes "
        "the purchasing power of money over time. It is usually measured by a "
        "consumer price index. Moderate, predictable inflation is normal; high or "
        "volatile inflation distorts saving and investment decisions.",
    ),
    (
        "What is a dividend?",
        "A dividend is a distribution of a portion of a company's profits to its "
        "shareholders, typically paid in cash on a per-share basis. Not all "
        "companies pay dividends; many growth firms reinvest profits instead.",
    ),
    (
        "What is working capital?",
        "Working capital is current assets minus current liabilities. It measures "
        "the short-term resources a business has to fund day-to-day operations. "
        "Positive working capital means current assets cover near-term "
        "obligations; persistently negative working capital can signal liquidity "
        "stress.",
    ),
    (
        "What is the difference between gross margin and net margin?",
        "Gross margin is gross profit (revenue minus cost of goods sold) divided "
        "by revenue, showing production profitability. Net margin is net income "
        "divided by revenue, after all operating costs, interest and tax. Net "
        "margin is always lower and reflects overall profitability.",
    ),
    (
        "What is a balance sheet?",
        "A balance sheet is a financial statement showing what a company owns "
        "(assets), what it owes (liabilities) and the residual owners' equity at a "
        "point in time. It always balances because assets equal liabilities plus "
        "equity.",
    ),
    (
        "What is an income statement?",
        "An income statement (or profit and loss statement) reports revenue, "
        "expenses and the resulting profit or loss over a period. It moves from "
        "revenue down through cost of goods sold, operating expenses, interest and "
        "tax to arrive at net income.",
    ),
    (
        "What is a cash flow statement?",
        "A cash flow statement tracks the actual cash moving in and out of a "
        "business over a period, split into operating, investing and financing "
        "activities. It reconciles accrual-based profit with the change in the "
        "cash balance and reveals whether earnings are backed by real cash.",
    ),
    (
        "What is market capitalisation?",
        "Market capitalisation is the total market value of a company's shares, "
        "calculated as the share price multiplied by the number of shares "
        "outstanding. It is a common measure of company size.",
    ),
    (
        "What is the difference between a bull and a bear market?",
        "A bull market is a sustained period of rising asset prices and optimism; "
        "a bear market is a sustained decline, conventionally a fall of 20% or "
        "more from recent highs, accompanied by pessimism.",
    ),
    (
        "What is an ETF?",
        "An exchange-traded fund (ETF) is a pooled investment that holds a basket "
        "of assets, such as an index of stocks, and trades on an exchange like a "
        "single share. ETFs offer diversification and typically low fees with "
        "intraday liquidity.",
    ),
    (
        "What is the time value of money?",
        "The time value of money is the principle that a sum available today is "
        "worth more than the same sum in the future, because today's money can be "
        "invested to earn a return. It underpins discounting and present-value "
        "analysis.",
    ),
    (
        "What is a credit rating?",
        "A credit rating is an assessment by an agency of a borrower's ability to "
        "repay debt. Higher ratings (such as AAA) indicate lower default risk and "
        "usually allow the borrower to pay lower interest; ratings below "
        "investment grade are called high-yield or junk.",
    ),
    (
        "What is short selling?",
        "Short selling is borrowing an asset, selling it, and aiming to buy it "
        "back later at a lower price to return it, profiting from a price fall. "
        "Losses are theoretically unlimited because the price can rise "
        "indefinitely.",
    ),
    (
        "What is the difference between fiscal and monetary policy?",
        "Fiscal policy is a government's use of taxation and spending to influence "
        "the economy. Monetary policy is a central bank's management of interest "
        "rates and the money supply. Fiscal policy is set by governments, monetary "
        "policy by central banks.",
    ),
    (
        "What is a hedge?",
        "A hedge is a position taken to offset potential losses in another "
        "position, for example buying a put option to protect a stock holding. "
        "Hedging reduces downside risk but usually also caps upside or costs a "
        "premium.",
    ),
    (
        "What is return on equity (ROE)?",
        "Return on equity is net income divided by shareholders' equity. It "
        "measures how efficiently a company turns the owners' capital into "
        "profit; a consistently high ROE signals strong profitability, though very "
        "high figures can also reflect heavy leverage.",
    ),
    (
        "What is the debt-to-equity ratio?",
        "The debt-to-equity ratio is total debt divided by shareholders' equity. "
        "It measures financial leverage: a higher ratio means a company relies "
        "more on borrowing, which amplifies both returns and risk.",
    ),
    (
        "What is an index fund?",
        "An index fund is a fund designed to track the performance of a market "
        "index, such as the S&P 500, by holding the same constituents. It offers "
        "broad diversification at low cost and is a passive investment strategy.",
    ),
    (
        "What is capital gains tax?",
        "Capital gains tax is a tax on the profit realised when an asset is sold "
        "for more than its purchase price. The rate and any allowances depend on "
        "the jurisdiction and often on how long the asset was held.",
    ),
    (
        "What is a yield curve?",
        "A yield curve plots the interest rates of bonds of equal credit quality "
        "against their maturities. A normal upward-sloping curve reflects higher "
        "yields for longer maturities; an inverted curve, where short rates exceed "
        "long rates, has historically preceded recessions.",
    ),
    (
        "What is amortisation?",
        "Amortisation is spreading the cost of an intangible asset, or the "
        "repayment of a loan's principal, over time. For a loan it means each "
        "payment covers interest plus a portion of principal so the balance "
        "reaches zero at maturity.",
    ),
    (
        "What is a mutual fund?",
        "A mutual fund pools money from many investors to buy a professionally "
        "managed portfolio of securities. Investors own units whose value tracks "
        "the fund's net asset value, priced once per day.",
    ),
    (
        "What does 'buy low, sell high' overlook?",
        "It overlooks that prices are uncertain and that identifying tops and "
        "bottoms in advance is extremely difficult. Consistent market timing is "
        "rarely achievable, which is why disciplined, diversified, long-horizon "
        "investing tends to outperform frequent trading.",
    ),
    (
        "What is a stop-loss order?",
        "A stop-loss order automatically sells a security once its price falls to "
        "a set level, limiting losses. It converts to a market order when "
        "triggered, so in fast-moving markets the execution price can be worse "
        "than the stop level.",
    ),
]


# --------------------------------------------------------------------------- #
# 2. Templated numeric problems
# --------------------------------------------------------------------------- #
def _numeric_examples(rng: random.Random, per_type: int, ranges: dict) -> list[tuple[str, str]]:
    """Numeric problems. Every bound comes from `ranges` (dataset_ranges.yaml)."""
    out: list[tuple[str, str]] = []

    r = ranges["pe"]
    for _ in range(per_type):
        price = rng.randint(*r["price"])
        eps = round(rng.uniform(*r["eps"]), 2)
        pe = price / eps
        out.append(
            (
                f"A stock trades at ${price} with earnings per share of ${eps}. "
                f"What is its price-to-earnings ratio?",
                f"The P/E ratio is price divided by EPS: {price} / {eps} = "
                f"{pe:.2f}. So the stock trades at about {pe:.1f} times earnings.",
            )
        )

    r = ranges["gross_margin"]
    for _ in range(per_type):
        revenue = rng.randint(*r["revenue"])
        cogs = rng.randint(r["cogs_floor"], revenue - r["cogs_headroom"])
        gp = revenue - cogs
        gm = gp / revenue * 100
        out.append(
            (
                f"A company has revenue of ${revenue}m and cost of goods sold of "
                f"${cogs}m. What is its gross margin?",
                f"Gross profit is revenue minus COGS: {revenue} - {cogs} = {gp}m. "
                f"Gross margin is gross profit divided by revenue: "
                f"{gp} / {revenue} = {gm:.1f}%.",
            )
        )

    r = ranges["current_ratio"]
    for _ in range(per_type):
        ca = rng.randint(*r["current_assets"])
        cl = rng.randint(*r["current_liabilities"])
        cr = ca / cl
        out.append(
            (
                f"Current assets are ${ca}m and current liabilities are ${cl}m. "
                f"What is the current ratio?",
                f"The current ratio is current assets divided by current "
                f"liabilities: {ca} / {cl} = {cr:.2f}. A ratio above 1 means "
                f"current assets cover short-term obligations.",
            )
        )

    r = ranges["roe"]
    for _ in range(per_type):
        ni = rng.randint(*r["net_income"])
        eq = rng.randint(*r["equity"])
        roe = ni / eq * 100
        out.append(
            (
                f"Net income is ${ni}m and shareholders' equity is ${eq}m. "
                f"What is the return on equity?",
                f"ROE is net income divided by shareholders' equity: {ni} / {eq} = {roe:.1f}%.",
            )
        )

    r = ranges["debt_equity"]
    for _ in range(per_type):
        debt = rng.randint(*r["debt"])
        eq = rng.randint(*r["equity"])
        de = debt / eq
        out.append(
            (
                f"A firm has total debt of ${debt}m and equity of ${eq}m. "
                f"What is its debt-to-equity ratio?",
                f"Debt-to-equity is total debt divided by equity: {debt} / {eq} = {de:.2f}.",
            )
        )

    r = ranges["compound"]
    for _ in range(per_type):
        principal = rng.randint(*r["principal"])
        rate = rng.choice(r["rates"])
        years = rng.choice(r["years"])
        fv = principal * (1 + rate / 100) ** years
        out.append(
            (
                f"You invest ${principal} at {rate}% compounded annually for "
                f"{years} years. What is the future value?",
                f"Future value = principal x (1 + rate)^years = "
                f"{principal} x (1 + {rate / 100:.2f})^{years} = ${fv:,.2f}.",
            )
        )

    r = ranges["eps"]
    for _ in range(per_type):
        ni = rng.randint(*r["net_income"])
        shares = rng.randint(*r["shares"])
        eps = ni / shares
        out.append(
            (
                f"A company reports net income of ${ni}m and has {shares}m shares "
                f"outstanding. What is its earnings per share?",
                f"EPS is net income divided by shares outstanding: "
                f"{ni} / {shares} = ${eps:.2f} per share.",
            )
        )

    return out


def build_examples(seed: int, numeric_per_type: int, ranges: dict) -> list[dict[str, str]]:
    """Return the full list of {instruction, output} finance examples.

    `ranges` is the parsed configs/dataset_ranges.yaml (the single source of the
    numeric bounds).
    """
    rng = random.Random(seed)
    pairs = list(CONCEPTS) + _numeric_examples(rng, numeric_per_type, ranges)
    rng.shuffle(pairs)
    return [{"instruction": q, "output": a} for q, a in pairs]


if __name__ == "__main__":
    import slm_common as C

    ranges = C.load_yaml("dataset_ranges.yaml")
    ex = build_examples(seed=42, numeric_per_type=45, ranges=ranges)
    print(f"{len(ex)} examples")
    print(ex[0])
