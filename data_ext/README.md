# External data

`ff5_monthly.csv`: Fama-French five research factors (Mkt-RF, SMB, HML, RMW, CMA) and the one-month
Treasury bill return (RF), monthly, July 1963 to August 2022, in decimals. Source: Kenneth R. French Data
Library, file `F-F_Research_Data_5_Factors_2x3.csv` built from the 202208 CRSP database, as mirrored in the
public GitHub repository `nsoojin/mlfactor`. Spot checks against the library: Mkt-RF October 2008 = -17.23%,
RF July 2006 = 0.40%. Used for excess-return Sharpe ratios and factor-adjusted alphas.
