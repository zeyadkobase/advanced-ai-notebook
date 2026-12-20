# Advanced AI Notebook

[Open in Google Colab](https://colab.research.google.com/github/zeyadkobase/advanced-ai-notebook/blob/main/Advanced_AI_Notebook.ipynb)

Original author: Zeyad Mohamed (MIT License).

Ten computer-vision projects from the CSE381 capstone catalog, balanced across all three
tiers, in **one Jupyter notebook**: classical geometry, image formation, and deep learning.
Every project generates its own data with **known ground truth**, so each result below is
a measured number, and the whole notebook runs offline on a laptop CPU in about 7 minutes.

![AR museum guide](images/p7_ar.gif)

## Results

| # | Project | Tier | Headline result |
|---|---|---|---|
| 1 | Document scanner | 1 | 30/30 pages found with no clicks (7 with a thumb over a corner); mean corner error 3.8 px |
| 2 | Ring-Road lane detector | 1 | lane-offset error 0.03 m by day **and** night; departure-warning recall 87 % |
| 3 | Cairo skyline panorama | 1 | 5 shuffled shots ordered automatically; gain compensation adds +6.5 dB PSNR vs the true scene |
| 4 | Egyptian coin counter | 1 | 249/249 coins identified (25 PT / 50 PT / 1 EGP); exact total on 25/25 photos |
| 5 | Smart parking | 2 | 97.9 % bay accuracy over a simulated day with camera shake, clouds and night |
| 6 | Desert HDR fusion | 2 | 98 % of the scene within ½ stop of true radiance; ghost removal 85 % → 97 % around a moving camel |
| 7 | AR museum guide | 2 | every fully visible marker tracked; pose error 2.7 mm / 0.8° (median) |
| 8 | Crop leaf-disease classifier | 3 | CNN beats colour/texture kNN (99.8 % vs 83 %); occlusion maps light up on the lesions |
| 9 | Arabic character & word reader | 3 | 87 % of letters in a **font never seen in training** (HOG+kNN: 65 %); dot-merging lifts word accuracy 8 % → 45 % |
| 10 | Hajj crowd-density estimator | 3 | count error 5.5 people/image vs 36 for blob counting; alarm 45 s before the area is overcrowded |

<table>
<tr><td><img src="images/p1_scanner.png"></td><td><img src="images/p2_lanes.gif"></td></tr>
<tr><td><img src="images/p3_panorama.png"></td><td><img src="images/p4_coins.png"></td></tr>
<tr><td><img src="images/p5_parking.gif"></td><td><img src="images/p6_hdr.png"></td></tr>
<tr><td><img src="images/p8_leaf.png"></td><td><img src="images/p9_words.png"></td></tr>
<tr><td><img src="images/p10_crowd.gif"></td><td><img src="images/p10_rate.png"></td></tr>
</table>

## How to run

```bash
git clone https://github.com/zeyadkobase/advanced-ai-notebook.git
cd advanced-ai-notebook
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Advanced_AI_Notebook.ipynb
```

Then choose **Run → Run All Cells**. Figures and GIFs are written to `outputs/`.
Tip: `pip install torch --index-url https://download.pytorch.org/whl/cpu` installs a much
smaller CPU-only PyTorch.

Project 9 needs one font with Arabic letters on your computer. Windows (Arial, Tahoma,
Times) and most Linux systems (Noto, FreeFont, DejaVu) already have one.

## What each project does

1. **Document scanner**: Canny → largest 4-corner contour → homography → adaptive threshold. A Hough-line detector plus an edge-support check finds pages even when a thumb hides a corner; all scans are batch-exported to one PDF.
2. **Lane detector**: auto-Canny → ROI → HoughLinesP → line grouping → temporal smoothing, with a lane-departure HUD, tested by day and by night.
3. **Panorama**: SIFT + ratio test + RANSAC across 5 shuffled shots, ordered by a maximum spanning tree of the match graph; overwrite, feather and multi-band blends compared against the true scene.
4. **Coin counter**: a bank card (ISO 85.60 × 53.98 mm) rectifies the table to millimetres; HoughCircles + radial edge refinement + a Lab b* colour check.
5. **Smart parking**: an empty-lot reference, phase-correlation stabilisation, edge density + NCC per bay, debounced; occupancy chart and a nearest-free-bay arrow.
6. **HDR**: Debevec & Malik response recovery implemented from the paper, weighted radiance merge, Reinhard tone mapping, ghost removal.
7. **AR guide**: chessboard calibration → ArUco detection → solvePnP (IPPE square) → a shaded pyramid, a floating info card and a campus building, anchored to three markers.
8. **Leaf disease**: GrabCut leaf segmentation + HSV/LBP features + kNN, against a CNN; occlusion maps; a robustness test under new lighting. PlantVillage plugs in with one variable.
9. **Arabic OCR**: Otsu + connected components + vertical-projection grouping of dots → CNN over 28 letters → word reader, tested leave-one-font-out.
10. **Crowd density**: blob counting and texture regression against a density-regression CNN; perspective-aware persons/m² map with safe / caution / overcrowded levels, plus a rise-rate alarm.

## About the data

All images are generated in code, with random angles, lighting, noise, blur and occlusion,
because that gives exact ground truth to measure against. Each project's last cell explains
how to swap in real photos or a public dataset (PlantVillage, AHCD/Hijja, ShanghaiTech).

## What I learned

Generating data with known ground truth caught real bugs that a picture never would have:
a confident-but-wrong contour (P1), a false peak caused by the parking lot's repeating bays
(P5), a CNN whose output layer died at zero (P10), and synthetic crowds packed more densely
than people physically can be (P10). In every deep-learning project, the classical baseline
showed exactly what the network adds.

## Built with

Python · OpenCV · NumPy · PyTorch · scikit-learn · scikit-image. CSE381 Computer Vision, MSA University.
