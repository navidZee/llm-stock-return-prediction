| stage | method | LO_ann_return_pct | LO_sharpe | LS_ann_return_pct | LS_sharpe | LS_sharpe_pre2020 | LS_sharpe_net_15bps | overall_rmse | overall_mean_rank_ic | overall_rank_ic_tstat |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Universe Equally-Weighted | 1.79 | 0.20 |  |  |  |  |  |  |  |
| V1_Paper | Deberta_Aggregated | -4.59 | -0.07 | -9.51 | -1.10 | -1.02 | -1.43 | 12.06 | -0.00 | -0.04 |
| V1_Paper | Deberta_Bottleneck | 4.52 | 0.31 | -5.58 | -0.55 | -0.17 | -0.86 | 12.06 | -0.02 | -1.70 |
| V1_Paper | Mistral_Aggregated | 1.64 | 0.18 | 6.40 | 0.51 | 0.31 | 0.32 | 12.19 | 0.02 | 1.67 |
| V1_Paper | Mistral_Bottleneck | 1.60 | 0.19 | 2.63 | 0.30 | 0.03 | 0.01 | 12.13 | 0.00 | 0.39 |
| Baseline | Sentiment_FinBert | 3.47 | 0.27 | -2.70 | -0.05 | 0.68 | -0.22 | 12.06 | 0.01 | 0.62 |
| Baseline | Sentiment_FinVader | 1.03 | 0.16 | -4.42 | -0.23 | 0.67 | -0.44 | 12.05 | -0.00 | -0.11 |
| V0_Base | V0_Mistral_Probe | 1.18 | 0.18 | -0.88 | -0.01 | -0.54 | -0.25 | 12.06 | -0.01 | -0.60 |
| V0_Base | V0_Mistral_ZeroShot | 10.06 | 0.51 | 13.21 | 1.21 | 1.19 | 0.94 | 12.10 | 0.01 | 1.52 |
| V2_Improved | V2_Deberta_Aggregated | -0.93 | 0.08 | -3.92 | -0.29 | -0.13 | -0.55 | 12.05 | 0.02 | 1.72 |
| V2_Improved | V2_Mistral_Aggregated | 4.38 | 0.30 | 1.48 | 0.22 | -0.14 | -0.15 | 12.07 | 0.00 | 0.35 |
| V2_Improved | V2_Mistral_Prompt_Lora | 7.29 | 0.42 | 6.91 | 0.67 | 1.17 | 0.42 | 12.24 | 0.03 | 2.28 |
