# Route shift: inputs per route and detection recall per fold

See `fusion/route_diagnostics.py`. Encoded 8-bit values (`build_fusion_data.py`; 255 = no return), medians over valid pixels.

## Inputs per route

| Route | Frames | No-return share | Intensity | Range | In masks: intensity | range | Fence poles | Fence: intensity | range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hava_E18 | 300 | 0.68 | 156 | 141 | 151 | 173 | 221 | 164 | 169 |
| Knuutilanranta | 59 | 0.14 | 162 | 107 | 181 | 119 | 45 | 194 | 97 |
| alakylantie/University-tuira-isko | 217 | 0.46 | 50 | 132 | 35 | 161 | 0 | – | – |
| alakylantie/isko-university | 41 | 0.44 | 50 | 128 | 40 | 115 | 0 | – | – |
| vt22 | 132 | 0.46 | 112 | 94 | 169 | 171 | 0 | – | – |
| vt7 | 207 | 0.69 | 147 | 131 | 169 | 89 | 695 | 173 | 91 |
| x200go | 132 | 0.34 | 45 | 112 | 38 | 135 | 0 | – | – |

## Recall of the route-CV RF-DETR-Seg 1248² models on their held-out routes (score ≥ 0.3, box IoU ≥ 0.5)

| Fold: routes | Class | Instances | Recall, any class | Recall, same class | Missed | Missed: median h × w (px) | range |
|---|---|---:|---:|---:|---:|---|---:|
| 0: Hava_E18 | fence_pole | 221 | 0.16 | 0.16 | 185 | 11 × 5 | 181 |
| 0: Hava_E18 | gantry_sign_pole | 37 | 0.84 | 0.78 | 6 | 19 × 52 | 239 |
| 0: Hava_E18 | light_pole | 488 | 0.93 | 0.93 | 32 | 20 × 8 | 219 |
| 0: Hava_E18 | traffic_pole | 116 | 0.52 | 0.52 | 56 | 9 × 10 | 223 |
| 1: vt7 | fence_pole | 695 | 0.19 | 0.19 | 563 | 24 × 6 | 89 |
| 1: vt7 | gantry_sign_pole | 66 | 0.29 | 0.27 | 47 | 10 × 24 | 164 |
| 1: vt7 | light_pole | 398 | 0.51 | 0.51 | 195 | 22 × 5 | 212 |
| 1: vt7 | traffic_pole | 154 | 0.11 | 0.10 | 137 | 9 × 8 | 199 |
| 2: alakylantie/University-tuira-isko | gantry_sign_pole | 517 | 0.72 | 0.67 | 145 | 19 × 36 | 213 |
| 2: alakylantie/University-tuira-isko | light_pole | 975 | 0.79 | 0.78 | 205 | 21 × 12 | 217 |
| 2: alakylantie/University-tuira-isko | traffic_pole | 389 | 0.63 | 0.62 | 142 | 14 × 8 | 180 |
| 3: x200go, alakylantie/isko-university | gantry_sign_pole | 93 | 0.82 | 0.82 | 17 | 21 × 41 | 185 |
| 3: x200go, alakylantie/isko-university | light_pole | 772 | 0.82 | 0.72 | 136 | 16 × 6 | 222 |
| 3: x200go, alakylantie/isko-university | traffic_pole | 453 | 0.57 | 0.56 | 196 | 12 × 8 | 190 |
| 4: vt22, Knuutilanranta | fence_pole | 45 | 0.64 | 0.64 | 16 | 11 × 5 | 139 |
| 4: vt22, Knuutilanranta | gantry_sign_pole | 69 | 0.80 | 0.75 | 14 | 21 × 64 | 200 |
| 4: vt22, Knuutilanranta | light_pole | 506 | 0.89 | 0.88 | 57 | 26 × 13 | 189 |
| 4: vt22, Knuutilanranta | traffic_pole | 125 | 0.42 | 0.37 | 72 | 16 × 10 | 162 |

## The same on the released test split: RF-DETR-Seg 1248² seed 0, per route of the test frames

| Test frames of | Class | Instances | Recall, any class | Recall, same class | Missed | Missed: median h × w (px) | range |
|---|---|---:|---:|---:|---:|---|---:|
| all | fence_pole | 95 | 0.46 | 0.46 | 51 | 15 × 6 | 112 |
| all | gantry_sign_pole | 78 | 0.73 | 0.68 | 21 | 24 × 62 | 205 |
| all | light_pole | 314 | 0.87 | 0.86 | 41 | 21 × 10 | 188 |
| all | traffic_pole | 124 | 0.69 | 0.69 | 39 | 12 × 9 | 180 |
| Hava_E18 | fence_pole | 15 | 0.67 | 0.67 | 5 | 14 × 6 | 143 |
| Hava_E18 | gantry_sign_pole | 2 | 0.50 | 0.50 | 1 | 24 × 138 | 249 |
| Hava_E18 | light_pole | 51 | 0.98 | 0.98 | 1 | 81 × 26 | 83 |
| Hava_E18 | traffic_pole | 12 | 0.50 | 0.50 | 6 | 24 × 18 | 188 |
| Knuutilanranta | fence_pole | 10 | 0.60 | 0.60 | 4 | 6 × 7 | 171 |
| Knuutilanranta | light_pole | 5 | 0.60 | 0.60 | 2 | 28 × 20 | 166 |
| Knuutilanranta | traffic_pole | 8 | 0.62 | 0.62 | 3 | 21 × 9 | 155 |
| alakylantie/University-tuira-isko | gantry_sign_pole | 54 | 0.85 | 0.81 | 8 | 26 × 71 | 203 |
| alakylantie/University-tuira-isko | light_pole | 108 | 0.87 | 0.87 | 14 | 14 × 14 | 186 |
| alakylantie/University-tuira-isko | traffic_pole | 48 | 0.77 | 0.77 | 11 | 16 × 9 | 172 |
| alakylantie/isko-university | gantry_sign_pole | 8 | 0.88 | 0.62 | 1 | 18 × 78 | 170 |
| alakylantie/isko-university | light_pole | 12 | 0.92 | 0.92 | 1 | 14 × 2 | 223 |
| alakylantie/isko-university | traffic_pole | 10 | 0.90 | 0.90 | 1 | 11 × 5 | 221 |
| vt22 | gantry_sign_pole | 2 | 0.50 | 0.50 | 1 | 41 × 63 | 189 |
| vt22 | light_pole | 42 | 0.95 | 0.90 | 2 | 43 × 26 | 180 |
| vt7 | fence_pole | 70 | 0.40 | 0.40 | 42 | 17 × 6 | 104 |
| vt7 | gantry_sign_pole | 12 | 0.17 | 0.17 | 10 | 22 × 46 | 222 |
| vt7 | light_pole | 51 | 0.73 | 0.73 | 14 | 16 × 4 | 235 |
| vt7 | traffic_pole | 18 | 0.39 | 0.39 | 11 | 7 × 6 | 236 |
| x200go | light_pole | 45 | 0.84 | 0.84 | 7 | 24 × 9 | 196 |
| x200go | traffic_pole | 28 | 0.75 | 0.75 | 7 | 6 × 6 | 145 |
