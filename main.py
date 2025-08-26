import norgatedata

# Norgate price volume data settings
priceadjust = norgatedata.StockPriceAdjustmentType.TOTALRETURN 
padding_setting = norgatedata.PaddingType.NONE 

def main():
    print("Hello from valentine-quant-us-equity!")

    symbol = 'AAPL'
    start_date = '1990-01-01'
    timeseriesformat = 'numpy-recarray'

    # Provides data on GOOG from 1990 until today in a NumPy recarray format, with explicitly set stock price adjustment and padding settings
    pricedata_recarray = norgatedata.price_timeseries(
        symbol,
        stock_price_adjustment_setting = priceadjust,
        padding_setting = padding_setting,
        start_date = start_date,
        timeseriesformat=timeseriesformat,
    )
    print(pricedata_recarray)

    indexname = 'Russell 3000'
    # indexname = 'S&P 500'  # Can also be an index symbol, such as $SPX, $RUI etc.

    idx = norgatedata.index_constituent_timeseries(
        symbol,
        indexname,
        timeseriesformat = "numpy-recarray",
    )
    print(idx)

if __name__ == "__main__":
    main()
