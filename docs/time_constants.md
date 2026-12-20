# IOB/COB time constants (Tier 2)

Written by `scripts/time_constants.py`, by the rule in PROTOCOL.md
(Stage 3, Derived inputs). T is the mean residence time of the
response, from the start of the input step;
tau = -dt / ln(1 - dt / T), dt = 5 min.

Meal sizes from `daily_meals` (10000 days, seed 0, 37349 meals): median 58 g, smallest 1 g, largest 117 g. Insulin: boluses of 1 and 5 U give the same T (rtol 1e-6).

| | T insulin (min) | T meal, median size (min) |
|---|---:|---:|
| median | 135.3 | 112.7 |
| min | 90.2 | 76.4 |
| max | 216.4 | 183.5 |
| **tau** (from the median; for IOB, of one stage, from T / 2) | **65.1** | **110.2** |

## Per patient

The smallest and largest meals are a sensitivity check only
(Ra is nonlinear in the meal size); they choose nothing.

| Patient | T insulin | T meal median | T meal smallest | T meal largest |
|---|---:|---:|---:|---:|
| adolescent#001 | 178.5 | 168.2 | 162.8 | 174.1 |
| adolescent#002 | 133.0 | 122.6 | 117.3 | 128.5 |
| adolescent#003 | 133.7 | 96.6 | 91.3 | 102.5 |
| adolescent#004 | 158.9 | 116.7 | 111.4 | 122.6 |
| adolescent#005 | 138.9 | 85.1 | 79.8 | 91.0 |
| adolescent#006 | 97.3 | 90.0 | 84.7 | 95.9 |
| adolescent#007 | 130.2 | 94.7 | 89.4 | 100.6 |
| adolescent#008 | 150.8 | 115.4 | 110.1 | 121.4 |
| adolescent#009 | 163.4 | 111.9 | 106.6 | 117.9 |
| adolescent#010 | 136.2 | 143.4 | 138.1 | 149.3 |
| adult#001 | 216.4 | 119.3 | 114.0 | 125.3 |
| adult#002 | 144.9 | 122.4 | 117.0 | 128.3 |
| adult#003 | 133.1 | 138.7 | 133.4 | 144.8 |
| adult#004 | 132.6 | 89.4 | 84.1 | 95.3 |
| adult#005 | 134.1 | 135.7 | 130.4 | 141.6 |
| adult#006 | 157.0 | 102.0 | 96.5 | 108.2 |
| adult#007 | 151.4 | 104.7 | 99.3 | 110.9 |
| adult#008 | 134.5 | 183.5 | 178.2 | 189.4 |
| adult#009 | 128.1 | 164.4 | 159.1 | 170.3 |
| adult#010 | 166.5 | 113.4 | 108.1 | 119.4 |
| child#001 | 122.3 | 100.4 | 95.1 | 106.5 |
| child#002 | 140.3 | 130.7 | 125.3 | 136.6 |
| child#003 | 90.2 | 88.5 | 83.2 | 94.5 |
| child#004 | 110.7 | 94.0 | 88.6 | 99.9 |
| child#005 | 114.5 | 163.9 | 158.6 | 169.8 |
| child#006 | 112.2 | 104.2 | 98.9 | 110.1 |
| child#007 | 141.7 | 147.1 | 141.1 | 154.7 |
| child#008 | 176.9 | 85.4 | 80.1 | 91.3 |
| child#009 | 111.0 | 76.4 | 71.0 | 82.6 |
| child#010 | 138.0 | 78.3 | 73.0 | 84.2 |
