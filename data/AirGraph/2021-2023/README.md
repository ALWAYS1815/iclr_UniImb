# AirGraph Dataset (2021–2023)

We could not locate the original data copy. This directory contains the current reconstruction and the data for the [daily distribution figure](../../../figs/AirGraph_2021_2023.png).

Each annual NumPy archive contains hourly PM₂.₅ observations for 1,341 stations. Divide `pm25_x10` by 10 to obtain µg/m³; its axes are `dates`, hour (0–23), and `station_id`. The `graph_label` axes are `window_end_hour` and `province`. Each label represents a 24-hour window, advanced hourly across the three years. Annual files are partitioned by window end time.

`station_province.csv` maps station IDs to provinces. `daily.csv` contains the daily label counts used for the figure. See [data credits](NOTICE.md) and [license](LICENSE-DATA).
