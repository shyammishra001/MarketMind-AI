# MarketMind AI

Indian equity research and prediction application.

## Features

- INDstocks token authentication
- NSE and BSE equity search
- Historical market data
- Technical analysis
- Historical pattern prediction
- Automatic search recording
- Prediction outcome tracking
- CSV export
- SQLite and PostgreSQL support

## Requirements

Python 3.11 or 3.12.

## Installation

    python -m pip install -r requirements.txt

## Start

    python -m streamlit run app.py

## Storage

Local installations use marketmind.db.

For cloud persistence, configure a private PostgreSQL
connection through the DATABASE_URL environment variable.

Never commit brokerage tokens, database credentials
or local database files to GitHub.

## Security

This is a single-user research application.

Do not expose it as a public multi-user service.
The history database is shared by the application.

## Prediction methodology

Predictions compare the latest completed daily candle
against similar historical market observations.

Historical frequencies are not guaranteed probabilities.

The application does not place orders.

## Limitations

- No full options scanner
- No independently verified news attribution
- No guaranteed prediction accuracy
- No persistent browser login across hard refreshes
- No automatic trading
- No independently validated intraday strategy
