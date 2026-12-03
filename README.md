# box-corner-detector
Author: Lance Elson
Finds the 8 corners of a cardboard box from a photograph, works out which corner is which (top‑front, bottom‑back, etc.), and flags the corners that are hidden behind the box.

Finds the 8 corners of a cardboard box from a photograph, works out which corner is which (top‑front, bottom‑back, etc.), and flags the corners that are hidden behind the box.

Modules:
a) box_synth.py - Draws synthetic box photos, with the corner positions known, so the network can train without hand‑labeling thousands of photos.

b) box_preprocess.py - Preprocesses training images for the network (resize, lighting clean‑up, random distortion), and builds their respective heatmaps

c) box_corner_heatmap.py - CNN with the training loop and prediction

d) box_geometry.py - Takes the network's 8 unlabeled dots and decides which dot is which corner, using plain geometry

Assumptions:
* The box sits upright on a surface (the "up" direction of the box is the up direction of the photo, give or take a small tilt).
* The camera is above the box looking slightly down (elevation 12–58° in the synthetic data), so the top face is always visible.
* The photo is upright (EXIF rotation is handled automatically).

--------

Install Dependencies:
pip install numpy pillow scipy torch torchvision

--------

Quick Start:
1. Look at the synthetic training pictures (no PyTorch needed)
python box_synth.py --out preview.png

2. Pre‑train on synthetic data only
python box_corner_heatmap.py train --epochs 40 --synth 6000 --bg_dir backgrounds/

3. (TBD) fine‑tune on 50–300 labeled photos of a real box
python box_corner_heatmap.py train --data annotations.json --init box_v2.pt --epochs 40 --lr 3e-4 --synth 1500 --real_repeat 8 --ckpt box_v2.pt

4. Predict on a photo
python box_corner_heatmap.py predict --image photo.jpg --ckpt box_v2.pt

--------

Annotation file format (annotations.json):

[
  {"image": "a.jpg",
   "keypoints": [[x, y, hidden], [x, y, hidden], ... 8 entries ...]},
  ...
]

example:
{
    "image": "photos/box1.jpg",
    "keypoints": [
      [2010, 2150, 0],
      [1380, 1760, 0],
      [2700, 1720, 0],
      [2050, 1330, 0],
      [2000, 2700, 0],
      [1400, 2250, 0],
      [2690, 2200, 0],
      [2060, 1880, 1]
    ]
  }

* x, y are pixel positions in the photo as a viewer shows it (EXIF rotation already applied).
* List the 8 corners in any order.
* hidden column is 1 for an occluded vertex (normally one corner; two when only the top and one side are visible), otherwise 0. It may be omitted.
* A corner you can't place: give a negative coordinate such as [-1, -1]. It is skipped during training (see the note in Section 8: any negative x or y triggers this).
* Image paths may be absolute or relative to the annotations file.

--------

Prediction outputs:

For --out prediction.png you get three files:
1. prediction.png: Your photo with corners circled (yellow = visible, red = hidden), the cube's edges drawn (green = normal, thin blue = edges touching a hidden corner) and names printed.
2. prediction.json: corners_unordered, scores, n_hidden, corners_ordered (name → [x, y]) and hidden_corners (names). Ordered fields are null if ordering failed.
3. prediction.csv: Columns corner,x,y,score,hidden. All coordinates are in the original photo's pixels.

--------

Module: box_synth.py
Generates synthetic images that look like a photo of a cardboard box on a cluttered surface, along with perfect corner labels.

Produces a contact sheet (4 columns). Green circles = visible corners, red = hidden corners. Each tile uses a fixed seed (the tile number), so the sheet is reproducible.

How a sample is built
1. Pose. Pick a random box shape, put an upright box at the origin, and place the camera on a ring around it (any compass direction, looking down 12–58°). Project the 8 corners into the picture.
2. Reject bad poses. Keep only poses where the top is visible and at least two faces are visible and 1 or 2 corners are hidden.
3. Give corners their names using the same rules box_geometry.py uses.
4. Background. Real photo crop (if you supply some) or procedurally generated gradient, floor lines and clutter shapes.
5. Shadow. A blurred dark patch under the base.
6, Paint each visible face with a cardboard texture, lit according to a random light direction, and warp it into place.

Design decisions:
* Orbiting camera instead of random 3‑D rotation. Boxes sit on tables, so a camera circling an upright box is more realistic than a box tumbling in space.
* Box fills 45–92% of the frame. Like a real photo. About 12% of samples use 95–115% so the box is cropped by the frame; in testing roughly 1 in 6 samples ended up with at least one corner outside the image. Those corners are flagged vis = False and simply not supervised.
* Visible faces only are drawn, each by warping a flat texture onto its on‑screen four‑sided shape (a perspective warp).
* Variety over perfection. Many cheap random textures and backgrounds so the network learns "box corner" rather than memorising one look.
* Real backgrounds are "the best option" (per the code comment): they stop the network from learning that "corners live on smooth gradients".

--------

Module: box_preprocess.py

Turns a picture into network input, distorts training images realistically, and turns corner positions into heatmaps. The same Preprocessor is used at training and prediction time so the network sees consistent input.

Constants:
IMAGENET_MEAN, IMAGENET_STD	-- standard values -- The colour scaling the pretrained ResNet expects
STRIDE -- 4 -- The heatmap is 4× smaller than the image (256 px image → 64×64 heatmap)

Photometric changes applied in training:
Each is random per image: low‑resolution blur‑and‑upsample (30% chance), brightness (0.55–1.45×), contrast (0.6–1.4×), colour saturation (0.4–1.4×), per‑channel colour cast (±10%), gamma (0.7–1.4), lighting gradient across the frame (40%), sensor noise (50%), Gaussian blur (40%, radius 0.3–1.6 px), JPEG compression (50%, quality 30–89).

Design decisions
* A box photographed in landscape must stay the right shape; squashing it to a square would distort the angles the geometry step depends on.
* EXIF handling up front. Otherwise a phone photo can arrive sideways while your annotations assume upright.
* Corners are not identity‑labelled, so a horizontal flip is a legitimate augmentation: a mirrored box is still just a box with corners.
* Heatmaps at ¼ resolution. Cheaper to compute; accuracy is regained by sub‑pixel decoding in box_corner_heatmap.py.
* Only 50% white balance. Cardboard is brown; a full grey‑world correction would turn it grey and erase a real cue.
* Robust contrast stretch with a safety check (hi - lo > 0.1) so a nearly blank image isn't turned into amplified noise.
* Heatmap peak forced to exactly 1.0. The focal loss treats "exactly 1.0" cells as the positives; rounding could otherwise leave a blob with no positive cell.

--------

Module: box_corner_heatmap.py

Defines the neural network, trains it, evaluates it and runs prediction. It is a command line tool with two commands: train and predict.

How the network works:
* Encoder: ResNet‑18 pretrained on ImageNet (it already "knows" edges and textures).
* Decoder: U‑Net style: three up‑scaling blocks that merge fine detail from earlier layers, ending in a 2‑channel heatmap at ¼ resolution.
* Output: raw scores ("logits"); pass through a sigmoid to get 0–1 likelihoods. Channel 0 → visible corners, channel 1 → hidden corner(s).
* Loss: CornerNet‑style "focal loss": strongly punishes confident mistakes and softly punishes wrong guesses near a true corner.
* Decoding: find local peaks (non‑maximum suppression), take the best 7 visible and 2 hidden, and refine each location to sub‑pixel using a weighted 3×3 average.
* Selection: keep one hidden corner always; accept a second (and reduce visible to 6) only if the second hidden peak scores ≥ --hidden_thr.

Command‑line options:

train:
--data
    Default: none
    Desc: Annotation JSON of real photos
--bg_dir
    Default: none
    Desc: Folder of real background images for synthetic data (every file in it must be a readable image)
--init
    Default: none
    Desc: Checkpoint to continue from (fine‑tune)
--size
    Default: 256
    Desc: Network input size (multiple of 32)
--epochs
    Default: 40
    Desc: Passes over the data
--batch
    Default: 32
    Desc: Images per step
--lr
    Default: 1e‑3
    Desc: Peak learning rate (decoder/head)
--bb_lr_mult   
    Default: 0.3
    Desc: Encoder learning rate = lr × 0.3
--sigma
    Default: 2.0
    Desc: Heatmap blob width in heatmap cells
--synth
    Default: 6000
    Desc: Synthetic images per epoch (new ones every epoch)
--real_repeat
    Default: 8
    Desc: How many times each real photo is repeated per epoch
--workers
    Default: 4
    Desc: Data‑loading processes
--no_pretrained
    Default: off
    Desc: Don't use ImageNet weights
--ckpt
    Default: box_v2.pt
    Desc: Where to save the best model

predict: --image (required), --ckpt, --out (default prediction.png), --min_conf (0.3), --hidden_thr (0.3), --no_tta, --csv.

Training details
* Data mix: With --data, real photos are split 85/15 into train/validation (fixed seed, so the split is repeatable), real training photos are repeated --real_repeat times, and --synth fresh synthetic images are mixed in. Validation uses only your real held‑out photos. Without --data, validation is 400 fixed‑seed synthetic images.
* Augmentation: Synthetic images: photometric + flip only (the generator already varies pose). Real images: geometric + photometric + flip.
* Optimiser: AdamW (weight decay 1e‑4), one‑cycle learning‑rate schedule with 10% warm‑up, gradient clipping at 5.0, mixed‑precision on CUDA only.
* Checkpointing: After each epoch it prints train loss, validation loss, mean corner error (px) and percentage of corners within 5 / 10 px; the model is saved whenever the mean pixel error improves.

Design decisions
* Order‑agnostic heatmaps + geometry afterwards. A box's corners look identical to each other (all are "just a corner"), so asking a network to learn "this is TF" is unlearnable. Instead the network only finds corners and flags hidden ones, and box_geometry.py names them. This is also why flip augmentation and flip‑averaging are safe.
* Separate "hidden" channel. A wireframe cube is ambiguous (which vertex is near/far?). Knowing the hidden corner removes the ambiguity.
* Pretrained ResNet‑18. Small, fast, and a good starting point with limited real data.
* Synthetic pre‑training, then real fine‑tuning. Cheap bulk learning first; a few hundred real photos then close the gap between fake and real.
* Peak decoding instead of regression. Heatmaps are easier to train and are spatially precise.
* Test‑time augmentation (TTA). The photo and its mirror image are both run and the heatmaps averaged, which reduces random errors.

--------

Module: box_geometry.py

Turns the network's 8 unlabelled points (6–7 visible + 1–2 hidden) into 8 named, ordered corners.

A box's 8 corners, seen through an ordinary (weak‑perspective) camera, always satisfy a simple linear relationship ("affine fit"). So:
1. List every plausible way of assigning the 8 dots to the 8 roles that respect which dots are hidden (at most 5040 candidates).
2. For each, measure how badly the dots fail to fit a box (the residual).
3. Keep the best‑fitting assignments. Several tie exactly because a cube looks the same when relabelled by symmetry.
4. Break ties with common sense: tops are above bottoms (gravity), TL is left of TR, and TF is the lowest top vertex in the image (nearest the camera).

Design decisions
* Test all candidates: ≤5040 candidates is small; testing all is simple, guaranteed to find the best fit, and avoids fragile hand‑written rules.
* Affine model. Exact for a distant (weak‑perspective) camera and close enough for a phone camera; it also doesn't need to know the box dimensions or camera lens.
* Hidden flags drive the search. The network says which dots are hidden, which massively reduces ambiguity.
* Tie‑breaking by gravity and left/right. Pure geometry can't tell a box from its upside‑down mirror twin, so these assumptions (upright photo, camera above) supply the final answer.
