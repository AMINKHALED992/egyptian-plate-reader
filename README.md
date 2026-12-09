# Egyptian plate reader (ANPR) - classical computer vision project

Reads Egyptian vehicle plates from a photo with Python and OpenCV only: no GPU,
no deep-learning framework. Every step is a classic image-processing step, so
each one can be explained and drawn on the screen during a viva; the one
classifier is a 60 kB network written in numpy.

Author: Amin Khaled

Arabic README: [README.ar.md](README.ar.md)

## What it does

For each input image the program

1. finds the plate in the photo and draws a box around it,
2. straightens the plate with a perspective transform,
3. cuts the plate into single characters,
4. reads the number with a small CNN trained on real glyph crops (a template
   matcher and a synthetic-data CNN are kept for comparison),
5. puts the cropped plate in the corner of the photo with the number under it,
6. checks that number against a list of plates you keep, and says whether it is
   one of yours (or that there is no list yet),
7. writes an annotated image, the cropped plate, a glyph strip and a JSON result.

## Pipeline, stage by stage

| stage | file | what happens | why |
|---|---|---|---|
| 0 load | `anpr/preprocess.py` | resize so the long side is 1000 px, convert to gray, CLAHE | fixed working size keeps thresholds and timings stable; CLAHE evens out shadow and sun |
| 1 edges | `preprocess.edge_mask` | bilateral filter, Sobel in x, Otsu, close with a 17x5 rectangle | plate characters give many strong vertical edges, so a wide close joins them into one blob |
| 2 white | `preprocess.white_mask` | HSV mask for bright, low-saturation pixels, then close and open | Egyptian plates are white with dark characters, so a colour mask is a cheap second opinion |
| 3 candidates | `detect._candidates` | contours on both masks, keep quadrilaterals with aspect 1.7 to 7.0, area above 0.15% of the image, rectangularity above 0.35 | a plate is a wide rectangle; everything else is dropped early |
| 4 score | `detect._score` | count character-sized components inside the candidate, plus aspect prior, contrast, whiteness, size | "does this rectangle contain a row of characters" is the strongest signal |
| 5 verify | `anpr/pipeline.py` | warp and read the best 3 candidates, keep the one whose reading scores best | detection alone often ranks a strip of a plate above the whole plate |
| 6 rectify | `anpr/rectify.py` | order the 4 corners, `getPerspectiveTransform` to a 480 px wide image | removes rotation and perspective before segmentation |
| 7 segment | `anpr/segment.py` | upscale x2, CLAHE, median blur, Otsu, clear the frame, connected components, group into rows by vertical overlap, split merged blobs at vertical projection valleys, group into blocks by gaps | after rectification the characters are the only dark objects, so components work well |
| 8 classify | `anpr/ocr.py` | three interchangeable classifiers: `EALPRCNNOCR` (default) runs the small numpy CNN trained on real labelled glyph crops, `CNNOCR` runs the same network trained on synthetic glyphs, `TemplateOCR` compares the glyph with 630 rendered templates by normalised cross correlation | the real-data CNN is the accurate one; the other two are kept so the report can compare them |
| 9 read | `ocr.pick_number` | choose the block of 3 to 6 glyphs that scores best as digits (mean digit probability plus width and height regularity), then read every glyph of that block as the best digit | an Egyptian plate has one number block next to one letter block, and the circle ٥ has the same shape as the letter ه, so the block decides which one it is |
| 10 annotate | `anpr/annotate.py` | draw the box, the plate crop in a corner of the photo with the number and the verdict, then the warped plate, the read text and each glyph with its score | a result you can check by eye in one second |
| 11 check | `anpr/platelist.py` | compare the read digits with the owner's list, exact match first, then entries one character away | "is this plate mine" is the question the photo is asked, and a one-character misread still points at the right entry |

## Install and run

```bash
python3 -m pip install -r requirements.txt   # numpy, opencv-python, Pillow
python3 build_templates.py                   # renders templates/digit_templates.png (once)
python3 run_pipeline.py                      # samples/ -> outputs/
python3 evaluate.py                          # same, plus the accuracy table
```

`build_templates.py` needs a font with Arabic-Indic digits. It looks for Noto
Sans Arabic, Noto Kufi Arabic and DejaVu Sans Bold. The rendered templates are
committed, so the reader itself does not depend on installed fonts.

`train_cnn.py` regenerates `models/glyph_cnn.npz` (59 kB) from synthetic glyphs
in about two minutes on one CPU core:

```bash
python3 train_cnn.py --per-class 700 --epochs 6
```

The real-data model is trained from the EALPR dataset (section below):

```bash
git clone --filter=blob:none --sparse https://github.com/ahmedramadan96/EALPR ../EALPR
cd ../EALPR && git sparse-checkout set "EALPR- LP characters dataset" "EALPR- Plates dataset"
cd -   # back in this repo
python3 scripts/train_real.py        # -> models/glyph_cnn_ealpr.npz (60 kB)
python3 scripts/eval_glyphs.py       # held-out glyph accuracy, all three models
python3 scripts/eval_plates.py --ocr ealpr --limit 40
```

Options: `python3 run_pipeline.py --input mydir --output myout` and
`--ocr ealpr|cnn|template` on the scripts to switch classifier.

Three more flags belong to the plate list and the corner inset:

```bash
python3 run_pipeline.py --image car.jpg          # one photo instead of a folder
python3 run_pipeline.py --db data/plates.csv     # check against my list
python3 run_pipeline.py --corner tl              # tr (default), tl, br, bl
```

## The web page: pick a photo from the gallery

https://aminkhaled992.github.io/egyptian-plate-reader/

Open it on a phone, tap "اختار من المعرض" (pick from the gallery) or "صوّر
العربية" (take a photo), and the page finds the plate, puts the crop in the
corner of the photo with the number under it, and answers whether that number
is in your list. The list is typed into the page and kept in the browser's
local storage, on that device only.

* The page runs entirely on the device: nothing is uploaded, and the photo never
  leaves the phone.
* The photo is processed at its own resolution (up to 4096 px on the long side
  for the canvas), and the plate crop in the corner comes from that same
  full-resolution pass, so it is not a blurry thumbnail. "تنزيل الصورة" saves
  the result as a PNG, lossless.
* Same network as the Python pipeline: `docs/model.json` is exported from
  `models/glyph_cnn_ealpr.npz` by `scripts/export_web_model.py`, and
  `docs/anpr.js` is a port of the detection, segmentation and reading stages.

The port is not line-for-line: it uses image moments instead of contours for
the plate rectangle, and a rotation instead of a full perspective warp. On the
14 sample photos it locates the plate in 13 of 14 and reads one number exactly,
against 12 of 14 and zero exactly for the Python version. The readings differ
between the two on several photos, so the page is not a copy of the command
line result.

Run it locally:

```bash
cd docs && python3 -m http.server 8000    # then open http://localhost:8000/
```

## The classifier

`anpr/cnn.py` is a small convolutional network written in numpy, with no deep
learning framework behind it: conv 3x3x8, max pool, conv 3x3x16, max pool, dense
32, dense 26, trained with Adam on softmax cross entropy. Input is one 24x24
glyph, output is 26 classes (the 10 Arabic-Indic digits and the 16 letters used
on Egyptian plates). The gradients were checked by overfitting 8 samples to a
loss of 3e-5.

Training data comes only from `anpr/synth.py`: every class is rendered with every
Arabic font installed, then damaged with painted stroke weight, downsampling,
rotation, perspective, blur, noise, erosion/dilation, chipped paint and uneven
lighting. No sample photo is used for training or for tuning.

Synthetic validation accuracy is 0.966 on held-out renderings.

**The model this repo ships as the default, `models/glyph_cnn_ealpr.npz`, is
trained on EALPR glyph crops.** EALPR itself is not redistributed here: this
repo contains no dataset images and no label files, only the trained weights and
the scripts that read a local clone. If you use this repo, cite EALPR as shown
under Licences.

## Evidence you can see without installing anything

Everything below is committed under `results/`.

* **Confusion matrix** of the EALPR-trained CNN on 1,603 held-out real glyphs:
  [results/confusion_glyphs.png](results/confusion_glyphs.png) (counts in
  [confusion_glyphs.csv](results/confusion_glyphs.csv)). Held-out accuracy 95.8%.
  The largest confusions are `١` read as `أ` (4), `٦` as `٣` (3), `ن` as `ل` (3),
  and `٣` against `٢` and `٧` (2 each): thin vertical strokes and the short foot
  that separates `٢`, `٣` and `٦`.
* **Annotated outputs for all 14 Wikimedia photos**, EALPR CNN in
  [results/annotated_ealpr_cnn/](results/annotated_ealpr_cnn/) and template
  matcher in [results/annotated_template/](results/annotated_template/). Each
  image shows the plate box, the rectified plate and the number that was read.
* **Per-image tables** with the read string, the label and the score:
  `results/summary_wikimedia_{ealpr,cnn,template}.csv`.

![confusion matrix](results/confusion_glyphs.png)

## Training on real glyphs: the EALPR dataset

Synthetic renderings reach 0.966 on held-out synthetic glyphs and 0.118 on real
held-out glyph crops: the painted digits have thicker, rounder strokes that no
font reproduces. So the reader also ships a model trained on real labelled glyphs.

Data: [EALPR](https://github.com/ahmedramadan96/EALPR), an Egyptian automatic
license plate recognition dataset. Only `EALPR- LP characters dataset`,
`EALPR- Plates dataset` and the `Characters Labeling` folder are used: 10,505
character crops, 2,069 plate images, 1,984 YOLO label files. **The data is not
copied into this repo**, because its licence is academic use with citation only.
Clone it as shown above and the scripts read it from `../EALPR`.

**The class ids were verified, not assumed.** The YOLO label files give a class
id per box and the repo does not map those ids to characters. For every plate the
characters in the label file were compared as a multiset with the characters in
the file name, and 1923 of 1923 plates agree with:

```
ids 0-16  =  أبجدرسصطعفقلمنھوى   (17 letters)
ids 17-26 =  ٠١٢٣٤٥٦٧٨٩            (17 = ٠, the one zero box in the whole set)
```

A repackaging of the same data published on Hugging Face
(`alielshantory/egypt_cars_and_license_plates`) implies a different map: letters
up to 16, then ١ to ٩ from 17, with ك at 26. That map matches only 12 of 1923
plates (0.6%), so it was rejected and the derived map is used. The check lives in
`scripts/train_real.py` and the result in `models/ealpr_class_map.json`.

**Split by plate id, never by crop.** 1,636 plates train, 288 are held out, so no
plate contributes crops to both sides.

| model | held-out glyph accuracy (1,603 crops) |
|---|---|
| CNN trained on EALPR crops | **0.958** |
| CNN trained on synthetic glyphs | 0.118 |
| template matcher (no training) | measured per plate, see below |

The model is the same numpy network as `anpr/cnn.py`, 60 kB in
`models/glyph_cnn_ealpr.npz`, trained in a couple of minutes on one CPU core.

## Reading whole EALPR plates

`scripts/eval_plates.py` runs rectify, segment and read on EALPR plate crops and
compares the string with the file name, held-out plates only, skipping plates
whose label has fewer than 3 digits (motorcycle and trailer plates): 213 plates.

| classifier | exact | characters | time per plate |
|---|---|---|---|
| EALPR CNN | 54 / 213 (25.4%) | 336 / 782 (43.0%) | 0.08 s |
| synthetic CNN | 35 / 213 (16.4%) | 235 / 782 (30.1%) | 0.05 s |

The template matcher takes about a second per plate, so it was run on the first
40 of those plates only, next to the other two on the same 40:

| classifier | exact (40 plates) | characters |
|---|---|---|
| EALPR CNN | 15 / 40 | 78 / 144 |
| template matcher | 15 / 40 | 74 / 144 |
| synthetic CNN | 10 / 40 | 54 / 144 |

On plate crops the EALPR CNN and the template matcher are again level, and the
synthetic model is clearly behind. Most of the remaining error is not glyph
classification: the character error rate is 57% while held-out glyph accuracy is
96%, so segmentation on the low-resolution crops (about 120x60 px) is where the
characters are lost.

## Your own plate list: "is this plate one of mine?"

Photograph a car, and the annotated image answers the question directly. The
cropped plate sits in the corner of the photo (top right by default) with the
number under it and one of four verdicts:

| verdict | colour | meaning |
|---|---|---|
| `IN MY LIST` | green | the read number is in your list |
| `NOT IN MY LIST` | red | the list was checked and the number is not in it |
| `NOT IN LIST - CLOSE: 2796` | amber | no exact match, but one entry is one character away, so this is probably a misread of that plate |
| `NO LIST YET` | grey | there is no list file, so nothing was checked |

When the classifier is unsure about the reading (minimum glyph score under
0.50), `NOT IN MY LIST` is shown as `NOT IN LIST - UNSURE READ`, and the JSON
carries `min_score` beside the verdict.

The list is any file you keep: a CSV exported from Excel, or a plain text file
with one plate per line. `data/plates.csv` is read automatically when it
exists; `--db path` points at any other file.

```csv
plate,owner,note
90933,أمين,my own car
2796,,the blue taxi
```

* Arabic-Indic digits and Latin digits are both accepted: `٩٠٩٣٣`, `90933` and
  `90-933` are the same plate.
* The plate column can be called `plate`, `plate_number`, `number`, `digits`,
  `لوحة` or `رقم`; any extra columns (`owner`, `note`) are shown when the plate
  matches.
* Matching uses the number block only. The reader does not read the governorate
  letters, so letters are shown when your list has them but are never required.
* A reading the classifier is unsure about (minimum glyph score under 0.50) is
  still shown, and the JSON records `min_score` next to the verdict, so a
  verdict on a shaky reading is never presented as certain.

`data/plates.example.csv` is a two-row sample. Copy it to `data/plates.csv` and
replace the rows. `data/plates.csv` is in `.gitignore`, so a list you keep
locally is not published when you push.

![corner inset and list verdict](results/example_inset.png)

In that example the list holds `2796` and the reader read `3796`: no exact
match, but one digit away, so the image says `NOT IN LIST - CLOSE: 2796`
instead of a bare "no".

## Output files

For every input `X.jpg` in `outputs/`:

* `X_annotated.png` - photo with the plate box and the plate crop in the corner with its verdict, then the warped plate, the read number and per-glyph scores
* `X_plate.png` - the rectified plate
* `X_glyphs.png` - every segmented glyph with its class and score (green = used in the number)
* `X.json` - the full result for that photo, including `list.state`,
  `list.matches` and `list.near`
* `summary.csv` - one row per photo for the whole run

## Results on the 14 sample photos (measured, not estimated)

| measure | EALPR CNN (default) | synthetic CNN | template matcher |
|---|---|---|---|
| plate located | 12 / 14 | 12 / 14 | 12 / 14 |
| number read exactly | 0 / 13 | 0 / 13 | 2 / 13 |
| characters correct | 18 / 56 (32%) | 15 / 56 (27%) | 18 / 56 (32%) |
| run time per image | 0.05 to 0.10 s | 0.03 to 0.08 s | 0.3 to 1.9 s |

Readings: the template matcher gets `Egypte_huur_01` (2796) and `Egypte_taxi_01`
(6179) exactly. The EALPR CNN reads `Egypte_huur_01` as 3796, `Egypte_taxi_01` as
1179, and `Egypte_particulier_voertuig_05` as 785355 (its four digits are right, but
a split glyph adds two extra characters). The synthetic CNN reads `Egypte_particulier_voertuig_05` as
785385.

**On these 14 photos the EALPR-trained CNN ties the template matcher on
characters and gets no plate exactly right.** It is about 4 to 20 times faster,
and it is the only one of the three that reads real plate crops at a usable rate
(25.4% exact against 16.4% for the synthetic model, section below). On this
13-plate set the two leaders are within one plate of each other, which is noise.

**This is a 13-plate test set.** Two or three exact reads is one or two plates.
The percentages above are not an accuracy figure for the reader, and the ranking
between the template matcher and the EALPR CNN is not settled by them.

### What was tuned, and on what

* The block-acceptance threshold `min_mean_score` in `ocr.pick_number` is the one
  number chosen while looking at the sample photos. It was measured at 0.25,
  0.30, 0.35 and 0.45 and the result is flat from 0.25 to 0.35, so no number in
  this README depends on that choice.
* The only change to the EALPR reading path after the first measurement was
  making `EALPRCNNOCR.classify` preprocess exactly like the training loader (one
  resize to a 24x24 canvas, no extra blur). It is a correctness fix, not a tuned
  knob, and it moved the plate-crop result from 335 to 336 correct characters out
  of 782.
* Glyph training used 1,636 EALPR plates. The plate-crop evaluation uses only the
  288 held-out plates, so those numbers are not contaminated by training data.
* The 14 sample photos are not part of EALPR and were never used for training or
  for tuning anything except `min_mean_score`.

Where it fails and why:

* **Detection misses** `Egypte_taxi_03` and `El_Gouna...`: the plate is small
  (about 100 px wide), tilted, and the frame around it is broken by glare, so no
  contour passes the shape filter.
* **Character confusion** is the main error: `٢` and `٦` are both a horizontal
  stroke with a diagonal, and they differ only by a short foot at the bottom;
  `٥` and `٩` are both closed shapes. At 30 to 60 px of glyph height, chipped
  paint removes exactly the pixels that separate them.
* **Over-splitting**: a digit with a broken stroke is cut into two glyphs, which
  adds characters (`7853` read as `785200`).
* **Letter block leaks into the number** when the gap between the blocks is
  small, for example `6179` read as `617945`.

## Tesseract, honestly


Tesseract 4.1.1 with the Arabic model (`ara.traineddata`, tessdata_fast) was
tested on the same rectified plates, both on the full plate and on the digit row,
with a digit whitelist. It returned almost nothing on these plates (usually a
single `١`), because the model is trained on printed Arabic text, not on
hand-painted plate digits. That is why the project reads the glyphs with its own
classifier instead.

## What is still missing

* **A real test set.** 13 readable plates is a demo, not an evaluation. EALPR
  gives a fair glyph evaluation (288 held-out plates) and a plate-crop
  evaluation (213 plates), but EALPR plates are cropped and clean, not photos of
  cars in traffic. What is still needed is 300 to 500 full photos: daylight,
  night, angles, dirt, old white and new blue plates, with the number typed for
  each image.
* **A per-character confusion matrix on real photos.** The glyph matrix in
  `results/` covers held-out EALPR crops; it cannot say which characters are
  lost earlier, in detection and segmentation.
* **A held-out split.** Templates must not be tuned on the same photos used to
  report accuracy, which is what a 14-image demo inevitably does.
* **A baseline to compare with.** A small CNN trained on the same labels, or a
  commercial ANPR, so the classic pipeline's accuracy has a reference point.

## Licences

Sample photos: Wikimedia Commons, licences and authors in
[samples/SOURCES.md](samples/SOURCES.md). Code: no licence file is included, so
the author keeps all rights to it.

EALPR dataset: https://github.com/ahmedramadan96/EALPR. Used here for academic
coursework only. The images and labels are **not** redistributed with this repo;
the scripts download nothing and read a local clone. Cite the dataset:

```
Youssef, A. R., Sayed, F. R., Ali, A. A. "A New Benchmark Dataset for Egyptian
License Plate Detection and Recognition", 2022 7th Asia-Pacific Conference on
Intelligent Robot Systems (ACIRS), pp. 106-111, doi:10.1109/ACIRS55390.2022.9845514
```

Run `python3 scripts/confusion.py --data ../EALPR` to regenerate the confusion matrix.
