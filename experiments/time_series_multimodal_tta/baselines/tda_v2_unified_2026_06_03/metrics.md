# Metrics

All numbers are from the frozen v2 main artifacts in `artifacts/`.

## Final Results

| dataset | base F1 | final F1 | delta F1 | base AUROC | final AUROC | delta AUROC |
|---|---:|---:|---:|---:|---:|---:|
| weather_ny | 0.6298 | 0.6641 | +0.0343 | 0.7509 | 0.7859 | +0.0350 |
| weather_sf | 0.5644 | 0.6727 | +0.1083 | 0.6587 | 0.7293 | +0.0706 |
| weather_hs | 0.6367 | 0.6201 | -0.0166 | 0.7098 | 0.7173 | +0.0075 |
| healthcare_mortality | 0.7475 | 0.8419 | +0.0944 | 0.9738 | 0.9938 | +0.0200 |
| healthcare_positive | 0.8902 | 0.9485 | +0.0583 | 0.9915 | 0.9927 | +0.0012 |
| finance_sp500 | 0.4139 | 0.4151 | +0.0012 | 0.6305 | 0.6298 | -0.0007 |
| finance_nikkei | 0.5046 | 0.5076 | +0.0029 | 0.6677 | 0.6670 | -0.0007 |

## Module Breakdown

| dataset | base F1 | evidence-context F1 | TDA F1 | final in-context F1 |
|---|---:|---:|---:|---:|
| finance_sp500 | 0.4139 | 0.4139 | 0.4139 | 0.4151 |
| finance_nikkei | 0.5046 | 0.5046 | 0.5046 | 0.5076 |
| weather_ny | 0.6298 | 0.6298 | 0.6298 | 0.6641 |
| weather_sf | 0.5644 | 0.5644 | 0.5891 | 0.6727 |
| weather_hs | 0.6367 | 0.6367 | 0.6367 | 0.6201 |
| healthcare_mortality | 0.7475 | 0.7764 | 0.7764 | 0.8419 |
| healthcare_positive | 0.8902 | 0.9377 | 0.9377 | 0.9485 |

## Audit Summary

| dataset | status | scope | in-context split |
|---|---|---|---|
| weather_ny | ok | main | test |
| weather_sf | ok | main | test |
| weather_hs | ok | main | test |
| healthcare_mortality | ok | main | test |
| healthcare_positive | ok | main | test |
| finance_sp500 | ok | main | test |
| finance_nikkei | ok | main | test |

No unified protocol warnings were reported when this baseline was frozen.
