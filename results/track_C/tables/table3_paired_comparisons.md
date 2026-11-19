| comparison | seed | diff | lo | hi | p | p_holm | significant |
|---|---|---|---|---|---|---|---|
| TAS (targeted + anchoring) vs Random + anchoring | 0 | 0.0035 | -0.0005 | 0.0074 | 0.0900 | 0.4500 | False |
| TAS (targeted + anchoring) vs Names appended | 0 | 0.0024 | -0.0015 | 0.0064 | 0.2520 | 1.0000 | False |
| TAS (targeted + anchoring) vs Anchoring only | 0 | 0.0018 | -0.0020 | 0.0056 | 0.3740 | 1.0000 | False |
| TAS (targeted + anchoring) vs Random 50% | 0 | 0.0015 | -0.0046 | 0.0070 | 0.6000 | 1.0000 | False |
| Random + anchoring vs Random 5% | 0 | -0.0010 | -0.0050 | 0.0034 | 0.6480 | 1.0000 | False |
| TAS (targeted + anchoring) vs Random + anchoring | 1 | 0.0037 | -0.0002 | 0.0075 | 0.0660 | 0.3300 | False |
| TAS (targeted + anchoring) vs Names appended | 1 | 0.0035 | -0.0003 | 0.0076 | 0.0660 | 0.3300 | False |
| TAS (targeted + anchoring) vs Anchoring only | 1 | 0.0019 | -0.0018 | 0.0058 | 0.3040 | 0.6080 | False |
| TAS (targeted + anchoring) vs Random 50% | 1 | 0.0018 | -0.0031 | 0.0062 | 0.4760 | 0.6080 | False |
| Random + anchoring vs Random 5% | 1 | -0.0036 | -0.0087 | 0.0011 | 0.1500 | 0.4500 | False |
| TAS (targeted + anchoring) vs Random + anchoring | 2 | 0.0022 | -0.0018 | 0.0062 | 0.2760 | 0.8220 | False |
| TAS (targeted + anchoring) vs Names appended | 2 | 0.0061 | 0.0016 | 0.0110 | 0.0060 | 0.0300 | True |
| TAS (targeted + anchoring) vs Anchoring only | 2 | 0.0019 | -0.0023 | 0.0066 | 0.3880 | 0.8220 | False |
| TAS (targeted + anchoring) vs Random 50% | 2 | -0.0030 | -0.0082 | 0.0029 | 0.2740 | 0.8220 | False |
| Random + anchoring vs Random 5% | 2 | 0.0042 | 0.0000 | 0.0084 | 0.0500 | 0.2000 | False |

Paired bootstrap over 312 concepts (difference in per-concept R@5); p_holm = Holm-corrected within each seed. Only TAS vs names-appended (seed 2) survives correction.
