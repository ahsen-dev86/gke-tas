| id | Strategy | Original words / image | All queries | Name queries | Common concepts | Rare concepts | Flickr t2i | COCO t2i |
|---|---|---|---|---|---|---|---|---|
| R8 | Anchoring only | 0.3100 | -12.0 [-14.6, -10.6] | -4.0 [-8.0, +2.8] | -13.6 [-15.8, -11.3] | +1.4 [-14.0, +9.9] | +14.3 [+11.1, +20.4] | +10.4 [+9.5, +11.8] |
| R12 | Names appended | 0.3100 | -23.9 [-24.0, -23.8] | -13.6 [-16.3, -10.9] | -25.8 [-26.5, -25.3] | -25.1 [-45.3, -13.7] | +3.4 [-2.0, +8.9] | -0.5 [-1.3, +0.3] |
| R11 | Random + anchoring | 0.8300 | +4.3 [+3.2, +6.0] | +6.1 [+0.6, +12.2] | +4.4 [+1.9, +7.1] | -0.1 [-18.5, +11.5] | +11.6 [+5.3, +16.7] | +7.9 [+6.5, +9.4] |
| R10 | TAS (targeted + anchoring) | 1.0700 | -0.3 [-3.3, +1.7] | +7.0 [+3.4, +11.7] | -1.7 [-5.0, +1.2] | -1.5 [-10.2, +6.2] | +9.3 [+8.7, +10.5] | +7.0 [+5.1, +8.4] |
| R13 | LLM fusion | 2.9600 | -32.1 [-33.9, -30.1] | -12.8 [-19.5, -7.3] | -36.1 [-36.8, -34.9] | -38.8 [-62.5, -25.1] | +28.7 [+19.4, +44.1] | +8.3 [+6.5, +10.4] |
| R2 | 50/50 mix | 5.4000 | -3.7 [-4.7, -1.9] | +2.2 [+0.9, +4.3] | -5.1 [-6.9, -2.4] | -2.5 [-4.4, +0.0] | +1.3 [-1.3, +3.4] | -0.8 [-5.7, +4.5] |

Advantage over random retention at the same number of original words per image, in percentage points of the R1→R0 gap: mean over 3 seeds [min, max]. Above 0 = better than keeping that much original text at random. R2 lies outside the random curve's range for some metrics (inside_curve = False). Flickr/COCO columns: there R0 scores BELOW R1, so a positive value means a LARGER drop on the zero-shot benchmark than random retention at that budget, i.e. worse.
