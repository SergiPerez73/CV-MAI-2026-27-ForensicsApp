# ForensicsApp course starter

ForensicsApp is the semester project shell for the MSc Computer Vision course.  
Students add a small, demonstrable image-forensics feature as the course moves  
from classical image processing to deep learning and interpretability.

The starter already provides:

- a Tkinter desktop interface with tool, image, and results areas;
- opening and exporting common image formats;
- a fit-to-window image preview;
- undo, redo, and reset-to-original behavior;
- a tiny plug-in-style contract for adding course functionality;
- one analysis example and one image-processing example.

## Quick start

Python 3.10 or newer is recommended.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```

On some Linux distributions, Tkinter is a separate system package. For example,  
Ubuntu/Debian users may first need `sudo apt install python3-tk`.

The complete student handout is [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md).

## Set 10.1: Zero-shot classification with CLIP

Install the optional model dependencies with `python -m pip install -e ".[clip]"`.
Open an image, choose **Set 10 > Zero-shot classification (CLIP)**, and enter
one candidate class or description per line. The image panel shows the open
image beside a horizontal chart of the ranked softmax probabilities; the
Results panel also lists the scores. CLIP ViT-B/32 weights (about 600 MB)
download the first time the tool runs; inference uses CUDA or Apple Silicon
when available and otherwise runs on CPU. Scores are relative to the candidates
you provide, so include an appropriate alternative when the image may not
match any of them. Use Undo or Reset to return to the original image.

## Set 11: U-Net food segmentation

Install the optional PyTorch dependency with `python -m pip install -e ".[segmentation]"`.
Choose **Set 11 > Train food segmentation (U-Net)**, select the `TrayDataset`
folder containing `XTrain`, `yTrain`, `XTest`, and `yTest`, and choose an output
folder. Training defaults to 15 epochs and batch size 16. Binary mode groups
classes 0–4 as not-food and classes 5–42 as food. Check **Multiclass (43 tray
classes)** in the training dialog to keep every dataset class ID (0–42) separate.
Both modes resize inputs to 208 x 128 and select the best checkpoint on a 15%
validation split: binary uses food Dice and multiclass uses macro Dice (the
average over classes present in either the predictions or the labels). The held-out
test split is evaluated after training. CUDA or Apple Silicon is used when
available; CPU training can take several minutes per epoch. Status and epoch
metrics appear in the progress dialog and are also printed to the terminal
with a `[Set 11]` prefix.

Each run saves `best_model.pt` and `training_results.json` in a timestamped
`unet_food_*` folder. To apply the model, open an image and choose **Set 11 >
Segment food with trained U-Net**, then select the checkpoint. The app detects
its mode automatically, including for previously trained binary checkpoints.
For binary models, choose a probability threshold and **Mask**, **Overlay**,
or **Probability overlay**. For multiclass models, each pixel gets its
highest-scoring class with no threshold. **Mask** displays the class IDs in
distinct colors; **Overlay** blends those colors onto the image and leaves
class 0 transparent. Multiclass training also records per-class test Dice in
`training_results.json`. The image can be saved or reverted with the normal app
controls. Only load checkpoints you created or trust.

## Useful commands

```
python -m forensics_app
python -m unittest discover -s tests -v
python -m compileall forensics_app
```

## Set 9.1: Detect objects with pretrained YOLO

Install the optional detector with `python -m pip install -e ".[yolo]"` in
your active environment. Open an image and choose **Set 9 > Detect objects
(YOLO)** to draw labeled boxes with confidence scores on the current image.
The Results panel lists detection counts by class. If there are no detections,
the image stays unchanged.

The detector loads the official weights from `sets/set9_images/yolo11n.pt`,
regardless of where you launch the app. If the file is missing, place a trusted
copy there before running detection. No GPU or blood-cell dataset is required.

When sharing a Python 3.11 environment with Set 8's TensorFlow 2.17, keep NumPy
and OpenCV compatible with it by installing with
`python -m pip install -e ".[yolo]" "numpy<2" "opencv-python<4.12"`.

## Set 9.2: Train a blood-cell detector

Select **Set 9 > Train blood-cell detector (YOLO)**. No open image is needed.
Choose `sets/set9_images/blood_cell.v1i.coco` as the input and select a folder
with room for a copy of the dataset and the training outputs. Set the number
of epochs and batch size (defaults: 50 and 16).

Each run creates a `blood_cells_*` folder with a converted `dataset` and a
`training` folder containing logs, plots, and `weights/best.pt` for Set 9.3.
Training starts from scratch with YOLO11 Nano, uses the validation split to
select the checkpoint, and reserves the test split for later. Training uses
CUDA when available and otherwise runs on CPU, which can take much longer.

## Set 9.3: Compare blood-cell detections

Open an unedited image from the run's `dataset/test/images` folder (or an
identical copy). Select **Set 9 > Compare blood-cell detections (YOLO)** and
choose the completed `blood_cells_*` run folder from Set 9.2. Only load a run
you created or trust.

The preview shows ground truth on the left and predictions with confidence
scores on the right. The Results panel lists box counts for each class. No
retraining is required; this is a visual comparison, not a test-set accuracy
measurement.

## Set 8.1: Train a classification CNN

Select **Set 8 > Train classification CNN**; no open image is needed.
TensorFlow is optional for previous sets. Install the CNN dependency in your
active environment with `python -m pip install -e ".[cnn]"`.
Native Windows TensorFlow versions used here run on CPU; use Colab or WSL2
for GPU training. Training runs synchronously, like previous training tools,
so the window may be unresponsive until it finishes. Epoch metrics appear
in the terminal.

Choose **Class folders** to select a training folder containing one subfolder
per class, with at least two images in each. Class names are sorted folder
names. Select the training folder, not a parent containing `train/` and `test/`.
Alternatively, **CIFAR-10 (download)** loads the notebook's dataset through
Keras. Only its 50,000 official training images are used; the official test
split is excluded from training and validation. Keras downloads the dataset
on first use and caches it for later runs.

Choose **Small CNN**, **VGG-style CNN**, or **InceptionV3** in the settings.
The small CNN follows the notebook: a 32-filter 3 x 3 ReLU convolution with
He initialization, 2 x 2 max pooling, flattening, a 100-unit ReLU dense layer,
and a softmax output with one unit per class. Images become RGB float32
arrays of shape 32 x 32 x 3, scaled to [0, 1] by dividing by 255. Local images
are resized using Pillow bilinear interpolation without preserving aspect ratio.
Labels are one-hot encoded in the saved class-name order.

The VGG-style CNN has two 32-filter 3 x 3 ReLU convolutions with same padding,
max pooling, flattening, a 128-unit ReLU dense layer, and softmax output.
Small CNN and VGG-style CNN train from scratch. InceptionV3 can train from
scratch with random weights or use **Transfer learning (ImageNet)** with a
frozen base, global average pooling, a 1024-unit ReLU dense layer, and softmax
output. Only the added dense layers train in transfer mode; the base's batch
normalization layers remain in inference mode. ImageNet weights are downloaded
by Keras on first use; this is separate from the CIFAR-10 dataset download.

InceptionV3 embeds bilinear resizing to 128 x 128 and scaling from [0, 1] to
[-1, 1] inside the saved model. The external input remains 32 x 32 RGB in
[0, 1], so no expanded dataset needs to be held in memory.

Settings default to 50 epochs, batch size 32, SGD learning rate 0.01, and
validation fraction 0.1, using categorical crossentropy and accuracy.
InceptionV3 uses Adam; selecting it defaults the learning rate to 0.001.
**Samples per class (0 = all)** limits the selected training dataset before
the train/validation split. Use 100 for up to 1,000 CIFAR-10 images; 0 retains
all images. The limit must be at least 2 when enabled. Sampling is random
without replacement and reproducible with seed 42; smaller classes retain
all available images. Folder images are selected before loading, and CIFAR-10
arrays are selected before float32 normalization. The passport records the
limit and actual selected class counts. The limit includes validation images.

Timestamped, immediately flushed terminal logs identify dataset scanning and
loading progress, TensorFlow initialization, InceptionV3 weight loading,
model compilation, epoch starts and training batches, validation, checkpoint
restoration, and saved files. Prediction, feature extraction, and projection
also report their loading/computation stages. t-SNE and UMAP emit their own
progress output. Training still runs synchronously in the desktop window.

Choose **Validation loss (minimum)** or **Validation accuracy (maximum)** to
select the best checkpoint. Training completes all requested epochs, then
restores the best validation weights before saving. Ties keep the first best
epoch. The passport records the chosen metric, best epoch, and best score;
results report accuracy and loss at that epoch, not the last epoch.
A reproducible stratified split (seed 42) reserves validation images before
training. Very small datasets reserve at least one validation image per class;
the passport records actual split sizes and per-class counts.

Each run creates `sets/Set8_images/output_YYYYMMDD_HHMMSS_microseconds` with:

- `model.weights.h5`: trained weights, including the classification layer;
- `architecture.json`: Keras architecture needed to reconstruct the model;
- `model_summary.txt`: expanded Keras layer summary, including nested
	InceptionV3 layers, output shapes, parameter counts, and trainable status;
- `passport.json`: dataset identity, sample sizes, ordered class names,
  preprocessing instructions, training settings, and full training and
  validation loss/accuracy history.

The result displays the full training and validation curves and links the saved
files. Results also lists each actual layer's type, output shape, parameter
count, trainable status, and settings such as kernel size, padding, and activation.
Nested InceptionV3 layers have hierarchical numbering. Total, trainable, and
non-trainable parameter counts appear separately.
The dense layer named `features` is available for later feature extraction.
## Set 8.2: Predict image class

Open an image, select **Set 8 > Predict image class**, and choose the
`passport.json` from a previous training output. Keep `architecture.json`
and `model.weights.h5` beside it. Only load bundles you created or trust.
The tool reconstructs the model and loads the saved best-validation weights;
it does not retrain or download pretrained weights.

The current image is converted to 32 x 32 RGB float32 pixels in [0, 1],
matching the passport. InceptionV3's additional preprocessing remains inside
the saved model. The prediction and all class probabilities are displayed
alongside the image. Results displays every passport field, including dataset,
sample counts, class order, preprocessing, training history, and selected best
epoch. The supported bundle format is the one produced by Set 8.1.

## Set 8.3: Extract test features

Select **Set 8 > Extract test features**; no open image is needed. Choose a
saved model passport, then a test folder containing the same class-named
subfolders as the passport, for example `sets/set8_images/test`.
Every class must have at least one image; unknown class folders are rejected.
Choose the batch size (default 32) and where to save the feature archive.

The tool uses the passport's `feature_layer` (`features`, the penultimate
dense layer) with inference mode enabled. It processes test images in batches
without training the model. The compressed `.npz` stores an N x D float32
feature matrix, true class labels, ordered class names, original image paths,
and JSON metadata containing the model passport and test-folder identity.
Small CNN produces 100-dimensional vectors, VGG-style CNN 128-dimensional
vectors, and InceptionV3 1024-dimensional vectors.

## Set 8.3: Project feature vectors

Select **Set 8 > Project feature vectors**, choose the saved feature `.npz`,
and select **t-SNE** or **UMAP**. Neither a loaded image, original test images,
nor the model files are needed. The plot colors represent true test classes,
not predicted labels. It uses all saved vectors without subsampling.

t-SNE exposes perplexity and iterations (minimum 250). UMAP exposes neighbor
count and minimum distance. Defaults adapt to the sample count; perplexity
and neighbors must be smaller than that count. Both methods use random seed
42. At least three vectors are required. UMAP is optional: install it with
`python -m pip install -e ".[projection]"`; t-SNE uses the existing scikit-learn
dependency. Projection is unsupervised and does not use labels to fit the 2D
embedding. Distances in the plot are not classification confidence scores.

## Set 6: Face detection

Open an image and select **Set 6 > Face detection**. Choose **Haar / AdaBoost**
for OpenCV's pretrained frontal-face cascade, or **YuNet** for face boxes,
confidence scores, and five facial landmarks. Both methods have configurable
detection settings and preserve the original image dimensions.

The Haar cascade is included with `opencv-python`. YuNet defaults to the local
model at `sets/Se6_images/face_detection_yunet_2023mar.onnx`; use **Browse...** to
select another location. If needed, obtain the model from
[OpenCV Zoo](https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx).
The tool does not download weights automatically. This tool detects faces in
the current image; it does not identify people or capture webcam video.

## Set 6: Eigenface builder

Select **Set 6 > Eigenface builder**; no open image is needed. Select your
existing training folder and test folder separately. The selectors initially
open at `sets/Set6_images/images/train_data/faces` and
`sets/Set6_images/images/test_data/faces`. There is no LFW or download option, and the
builder never re-splits or copies the images.

When a selected folder contains `faces/` and `non_faces/`, only `faces/` is
loaded. Flat face folders use filename stems as sample identifiers; folders
organized by person use the person subfolder names as labels. The tutorial's
face/non-face dataset does not supply person identities, so its sample
identifiers cannot be used as person names for recognition. Local images must
already be cropped and aligned faces; the builder resizes them but does not
detect or align faces automatically.

Set **PCA components (K)**, defaulting to 20, and the face width and height,
defaulting to 37 x 50 grayscale pixels. All K eigenfaces are displayed; there
is no separate preview-count setting. K must be between 1 and the smaller of
the pixel count and training-image count minus one. Results include the
percentage of variance explained by the retained components.

Each build automatically creates a folder at
`sets/Set6_images/images/output_YYYYMMDD_HHMMSS_microseconds`; there is no
output-folder prompt. The builder writes only `labels.json`
with original image paths, names/sample identifiers, and train/test membership,
and `eigenfaces.npz` with the training mean, eigenfaces, training PCA
coefficients, train/test labels and absolute image paths, image shape, and
explained-variance ratios. Keep the original images at those paths for point 3.
Only training images are used to fit PCA; whitening is disabled to match the
PDF's projection formula. Images are represented as grayscale values in [0, 1].
This tool prepares the model but does not perform recognition itself.

## Set 6: Face recognition

Open a cropped test face image, then select **Set 6 > Face recognition**.
Choose an `eigenfaces.npz` saved by the builder and its training image folder.
The currently displayed image, including any applied edits, is the query;
there is no test-image picker. The model picker initially opens in the latest
timestamped output folder, and the training-folder picker opens in
`sets/Set6_images/images/train_data/faces`.

Set **Similar faces to retrieve**, defaulting to 3, to any positive whole
number. If fewer training samples exist, all available samples are retrieved.

The tool converts the test face to grayscale, resizes it to the saved model's
dimensions, scales pixels to [0, 1], subtracts the saved training mean, and
projects onto the saved eigenfaces. It compares these coefficients to the
training coefficients using Euclidean distance, without re-training PCA.

The gallery shows the test face and the requested closest training images,
with their names, distances, and normalized voting weights. Larger result
sets wrap into multiple rows. Each positive-distance weight is proportional
to `1 / distance`, with all image weights summing to 1. Weights are summed
per label, and the label with the highest total is the voting result.
Exact zero-distance matches share all the weight equally, with other matches
receiving zero. Equal label totals favor the label encountered first in the
nearest-first results. The gallery and results show the winner and its vote
share; results also show every per-label score and per-image weight.

Results also include the resolved training image paths. Names are read from
the model, so a separate label-file selection is unnecessary. Training images
are located within the selected folder by saved filenames, using person
subfolders to disambiguate duplicate filenames. Select the same dataset used
to build the model; missing or ambiguous files produce an error. The dataset
may be moved, provided its filenames and person folders are preserved.
The vote share is not a calibrated confidence or an unknown-person rejection
decision. No download is performed.

## Set 7: Codebook construction

Select **Set 7 > Codebook construction**; no open image is needed. Choose
`sets/Set7_images/train`, containing `butterfly/`, `dalmatian/`, and `kangaroo/`.
Only this training folder is read. The separate `test/` folder has the same
three class subfolders and is reserved for subsequent histogram visualization
and classification.

The dataset uses a reproducible, per-class 80/20 split (random seed 42):

| Class | Train | Test |
| --- | ---: | ---: |
| butterfly | 73 | 18 |
| dalmatian | 54 | 13 |
| kangaroo | 69 | 17 |

The settings dialog uses these parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `words` | 10 | Number of visual words, K |
| `pyramid_levels` | `(1, 4, 16)` | Number of crops at each level, giving 21 crops |
| `step` | 8 | Dense grid spacing in pixels at each octave's resolution |
| `sift_size` | 8 | SIFT spatial bin width in pixels at octave 0, scale 0 |
| `n_octaves` | 3 | Number of Gaussian octaves |
| `n_scales` | 3 | Scale layers per octave |
| `sigma_min` | 1.6 | Base Gaussian blur |
| `max_image_size` | 256 | Maximum resized image dimension |

The SIFT parameter names `n_octaves`, `n_scales`, and `sigma_min` match Set 5.
Unlike Set 5's detected keypoints, this tool uses an upright dense grid so
`step` controls sampling. Images keep their aspect ratio and are never upscaled.
The default K remains 10 rather than the PDF's `10 * number_of_classes` rule.

Processing is separated into these functions:

1. `prepare_image` converts to grayscale and resizes once.
2. `split_pyramid` makes independent crops: the whole image, four quadrants,
	and sixteen cells by default. Region counts must be perfect squares.
3. `extract_sift` computes local 128-value SIFT descriptors within each crop,
	using the configured grid, size, octaves, scales, and blur.
4. `extract_pyramid_sift` runs extraction on every crop, retaining region order.
5. `build_codebook` learns K centers from the training descriptors using MiniBatchKMeans.
6. `compute_histograms` assigns each crop's descriptors to the nearest centers
	and concatenates its K-bin word counts. Empty crops contribute K zeros.
7. `extract_phow` encodes a new image using the same settings and learned centers.

Thus `(1, 4, 16)` produces a `21 * K` image vector, or 210 values with K=10.
Each individual SIFT descriptor still has 128 values. Histograms saved by
codebook construction are raw counts, without normalization or level weighting.
Classification is trained separately.

Within each crop, bin width and Gaussian blur increase by
`2 ** (octave + scale / n_scales)`. The grid step doubles per octave.
OpenCV computes gradients in the explicitly selected Gaussian octave and layer.
Scales that cannot fit their spatial bin centers inside a crop contribute no
descriptors. OpenCV handles border samples within the wider interpolation support.

Each cluster center is a visual word. The gallery adjusts to K and shows
the training patch whose descriptor is closest to each center; the patches
are representatives, not images reconstructed from descriptor coordinates.
They show the nominal four-bin-wide region from the source pyramid crop,
not the blurred Gaussian image or the full interpolation support.

Each build saves `codebook.npz` in a new
`sets/Set7_images/output_YYYYMMDD_HHMMSS_microseconds` folder. It contains the
K-by-128 centroid matrix (`centers`), representative `patches`, `train_labels`,
`train_paths`, and `train_histograms` with one `sum(pyramid_levels) * K` vector
per training image. All extraction parameters from the table are saved, except
`words`, which is given by the number of centers. The `descriptor_method` value
`spatial_pyramid_dense_sift_v3` distinguishes this pipeline from older archives.
Rebuild old codebooks before using them with this extractor. Test images are
never used to learn the vocabulary or training histograms.
OpenCV and scikit-learn provide extraction and learning. Joblib stores classifiers.

## Set 7: Visual word histogram

Open a test image, then select **Set 7 > Visual word histogram** and choose a
saved visual-word model (`codebook.npz`). No image picker is shown. Extraction
uses the settings saved in that codebook; outdated models must be rebuilt.

The image output shows the opened image, a normalized K-bin histogram pooled
across regions, and the complete normalized spatial-pyramid vector. With the
default levels and K=10, the latter has 210 bins. Empty regions contribute zeros.
The result replaces the current image in the main view. Use Undo to restore it.

## Set 7: Predict class

Open an image and select **Set 7 > Predict class**. Choose either:

1. **Train and save classifier**: select a visual-word model, then a training
	folder containing `butterfly/`, `dalmatian/`, and `kangaroo/`, and a destination
	for the `.joblib` classifier. Each class needs at least two training images.
	Only the selected training folders are read; test images are not used in fitting.
2. **Load saved classifier**: select a previously saved `.joblib` file. No training
	folder or separate visual-word model is needed. Only load files you created or
	trust: joblib uses pickle and loading an untrusted file can execute Python code.

Training extracts pyramid histograms using the selected codebook, applies L1
normalization and an additive chi-squared feature map, then fits a class-balanced
linear SVM with probability calibration. The saved classifier includes the
codebook centers, extraction settings, normalization, feature map, and fitted SVM.
Reusing it does not depend on the original codebook file or training image paths.

Prediction shows the opened image and histograms with the highest-probability
class and its estimated probability. All three probabilities appear in the
tool details. The result replaces the current image in the main view, and Undo
restores the previous image. Images producing no descriptors are
rejected rather than classified from an empty feature vector.

## Course roadmap

The shell is intentionally neutral about the algorithms. Possible tool modules  
can follow the syllabus: filtering and edges, HOG, SIFT, bag of visual words,  
face detection/recognition, CNN classification and detection, transformers,  
semantic segmentation, and visualization/interpretability. Model weights and  
datasets should not be committed to the starter repository; document where they  
come from and keep paths configurable.
