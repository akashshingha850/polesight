# Cross-dataset candidates for the head and refiner

Literature search of 4 Nov 2026 (web search and the papers' own pages) for a second LiDAR dataset with pole-class labels. Only what the sources state is recorded; "unverified" marks what a search did not settle. Slide: "Future approaches: validation, data, models" (references 37–40).

PoleSight frames are 1024 × 128 range images, so the fix is most likely to transfer to short frames from spinning sensors. A dataset without ring structure (Toronto-3D, Parkville-3D) needs range-image generation, which is the co-author's RangeGen work.

| Dataset | Sensor, size | Pole labels | Instances | Notes |
|---|---|---|---|---|
| SemanticPOSS [Pan et al., arXiv 2002.09147](https://arxiv.org/abs/2002.09147) | Hesai Pandora, 40-line; 2,988 scans, 14 classes | pole, trunk, traffic sign, fence | Point-wise and instance labels; the paper's instance counts are for dynamic classes (people, cars). Pole instances unverified | SemanticKITTI file layout; shortest frames of the candidates |
| Waymo Open, 3D semantic segmentation [waymo.com](https://waymo.com/open/challenges/2024/3d-semantic-segmentation/) | Native range images; 2,030 labelled segments | Pole, Sign, Traffic Light, Tree Trunk (23 classes, up to 28 in newer listings) | No instance IDs for these classes found (the camera panoptic labels cover vehicles, pedestrians, cyclists only) | Non-commercial licence |
| SemanticKITTI pole instances [Dong et al., arXiv 2208.07364](https://arxiv.org/abs/2208.07364) | Velodyne HDL-64 | Poles, traffic signs, trunks, clustered into instances for sequences 00–10 | Pseudo instances from clustering, not annotated | Released by the authors; same paper hand-labels pole positions in NCLT session 2012-01-08 (HDL-32E) and uses MulRan (Ouster OS1-64) |
| KITTI-360 [arXiv 2109.13410](https://arxiv.org/abs/2109.13410) | Velodyne HDL-64 | pole, smallpole, traffic light, traffic sign | Annotated as 3D bounding primitives; per-frame visibility must be derived from point counts | Already in the slide |
| Paris-Lille-3D [npm3d.fr](https://npm3d.fr/paris-lille-3d) | Velodyne HDL-32E on a van; 143.1 M points, 50 classes (9–10 for the benchmark) | Pole classes | A figure caption shows one colour per instance; format unverified | Same sensor type as PoleSight (mobile mapping) |
| Toronto-3D [arXiv 2003.08284](https://arxiv.org/abs/2003.08284) | Mobile LiDAR, 1 km, 78.3 M points | One merged "Pole" class (utility poles, signs, lamp posts) | No | Semantic only |
| Parkville-3D, Pole-NN [ISPRS Annals 2024](https://isprs-annals.copernicus.org/articles/X-4-W5-2024/333/2024/) | Mobile LiDAR street scenes | Fine-grained pole-like object classes | Unverified | Download location and licence not found |
| Pole-like road furniture, DANS [10.17026/dans-xw8-wsdd](https://doi.org/10.17026/dans-xw8-wsdd) | MLS, about 8.7 GB | Pole-like furniture | Unverified | Listed in the search; documentation not read |

Checked and not suitable: PandaSet (annotations omit pole, fence, trunk, parking, per a cross-dataset study) and nuScenes-lidarseg (no separate pole class found in the sources).

Not checked: Rellis-3D (off-road; class list not confirmed), Argoverse 2, ONCE.

## Suggested order

1. **SemanticPOSS.** Shortest frames and a different sensor; check the label files for pole instances. If poles are semantic only, derive instances by connected components, as Dong et al. do, and say so.
2. **Waymo Open.** Native range images and a pole label, at the price of derived instances and a non-commercial licence.
3. **KITTI-360** or **Paris-Lille-3D** for instance-level poles, at the cost of range-image generation for the latter.

Whichever is used, the evaluation needs the same native-frame scorer and a label-noise reference measured on that dataset (1-px shift), because mAP50-95 on 2–4 px poles depends on it.
