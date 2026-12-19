"""
option_engine.py — High-Liquidity NSE F&O Watchlist Fallback.
NOTE: Live option strikes, LTP, Greeks, and Lot Sizes are fetched strictly from
INDstocks Live API (/market/option-chain & /market/instruments?source=fno) in api_client.py.
"""

TOP_FNO_WATCHLIST = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "INFY",
    "TCS",
    "AXISBANK",
    "TATAMOTORS",
    "TATASTEEL",
    "BAJFINANCE",
    "ITC",
    "LT",
    "BHARTIARTL",
    "SUNPHARMA",
    "M&M",
    "SWIGGY",
    "ZOMATO",
    "MARUTI",
    "WIPRO",
    "HCLTECH",
    "NTPC",
    "ONGC",
    "TITAN",
    "ADANIENT",
    "ADANIPORTS",
]
