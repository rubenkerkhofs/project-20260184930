# Monthly coal production and consumption, India

`coal_monthly.csv`: all-India coal production and coal consumption (million
tonnes) per month, fiscal years 2022-23 and 2023-24 (April to March).

Source: Ministry of Coal, Energy Cell, *Annual Report 2023-24* (Nominated
Authority), Figure 2.9 "Monthly coal production in India" and Figure 2.11
"Monthly coal consumption in India", pages 26 and 28.
https://coal.gov.in/sites/default/files/2024-03/10-07-2024a-energy.pdf
(downloaded 2026-11-07).

The figures are line charts without data labels; the values were read off the
charts (precision about +-1 Mt). Annual sums check against the reported totals:
production 891.5 vs 893.19 Mt (2022-23); consumption 1,127 Mt and 1,232 vs
1,230.88 Mt (2023-24). Production in March 2024 lies above the chart's axis
(110 Mt) and is set to the reported annual total (997 Mt) minus the other
eleven months: 117.5 Mt.

Used by `prisk.seasonality`: consumption gives the seasonal profile of demand,
production in the monsoon months (June to September) the cap on mine output.
