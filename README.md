<div align="center">

# Tap water fingerprinting with a convolutional neural network

Photographs of dried tap-water drops, assigned by a small CNN to groups of waters with similar chemistry.

**Xiaoyan Li**, Alyssa R. Sanderson, Selett S. Allen and Rebecca H. Lahr (Michigan State University)

[![Journal](https://img.shields.io/badge/The%20Analyst-145%2C%202020-0b7285)](https://doi.org/10.1039/C9AN01624D)
[![Language](https://img.shields.io/badge/code-Python%20%2B%20PyTorch-3776AB)](CNN_main.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1039%2FC9AN01624D-blue)](https://doi.org/10.1039/C9AN01624D)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.3550247.svg)](https://doi.org/10.5281/zenodo.3550247)

[**Project page**](https://lixiaoyan629.com/projects/analyst/) &nbsp;·&nbsp; [**Paper (Analyst, open access)**](https://doi.org/10.1039/C9AN01624D) &nbsp;·&nbsp; [**Models and code archive (Zenodo)**](https://doi.org/10.5281/zenodo.3550247)

<picture>
  <source srcset="docs/assets/hero.webp" type="image/webp">
  <img src="docs/assets/hero.gif" width="760" alt="Animated redraw of Figures 3, 6 and 7B of the paper: residue photographs of Michigan tap waters sorted into six chemistry groups, and the group that the first trained CNN assigned to each of the 120 test images. Below the matrix are 80%, the test accuracy stated in the abstract, and 76.7 ± 3.0%, the mean test accuracy of ten CNNs.">
</picture>

<sub>Animated redraw of Figures 3, 6 and 7B of the paper, using the paper&rsquo;s own counts, and of the two accuracy figures it states (abstract; Results and discussion).</sub>

</div>

---

## At a glance

| Quantity | Value | What it measures | Source |
|:--|:--|:--|:-:|
| Tap waters | 30 samples from southern Michigan | Collected from a range of water treatment systems, in six chemistry classes | Experimental, Fig. 6 |
| Photographs | 300 in total | Ten per water, five fresh and five stored at 4 &deg;C; 180 for training and 120 for testing | Methods |
| Accuracy in the abstract | about 80% | The authors&rsquo; summary figure for assigning test images to chemistry classes | Abstract, Results and discussion |
| Test accuracy of ten independent CNNs | **76.7 &plusmn; 3.0%** | Mean and standard deviation over the last 100 epochs of ten networks | Results and discussion, Fig. 7A |
| Test accuracy of the first CNN | 101 of 120 images (84.2%) | Images on the diagonal of the confusion matrix of the first trained network | Fig. 7B |

The class labels are groups from a cluster analysis of the measured water chemistry. The authors call the work a proof of concept; [What this does and does not show](#what-this-does-and-does-not-show) gives the limits they state.

## Contents

- [Overview](#overview)
- [Method](#method)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [What this does and does not show](#what-this-does-and-does-not-show)
- [Repository layout](#repository-layout)
- [Reproducibility notes](#reproducibility-notes)
- [Citation](#citation)
- [License](#license)

## Overview

Tap water leaves a residue when a drop dries, and the rings, particles and clearings of that residue depend on the dissolved salts. The paper asks whether a photograph of such a residue carries enough information about the water&rsquo;s chemistry to be read by a small neural network, using equipment that costs little: a 2 &micro;L drop on mirror-finish aluminium, a phone camera and a 30&times; loupe that the authors price at $18. A drop is left uncovered for 20&ndash;30 minutes or until it is dry.

This repository holds the code that trains and analyses the network, the ten trained networks, the test results of the ten runs epoch by epoch, and the 30 class labels. It does not hold the 300 photographs (see [Data](#data)).

<p align="center">
  <img src="docs/assets/fig2_workflow.jpg" width="760" alt="Four panels showing the protocol: a pipette placing a water drop on an aluminium sheet; a drop photographed at three times as it dries; a phone held over a loupe; and a residue photograph of Detroit tap water with its ring features outlined.">
</p>

<p align="center"><sub>Figure 2 of the paper: the four-step protocol. &copy; The Royal Society of Chemistry 2020, <a href="https://creativecommons.org/licenses/by-nc/3.0/">CC BY-NC 3.0</a>.</sub></p>

## Method

```mermaid
flowchart TB
    A["30 Michigan tap waters"]
    B["Water chemistry measured<br/>(13 parameters used)"]
    C["CLARA cluster analysis:<br/>six classes, used as labels"]
    D["2 µL drop dried on aluminium,<br/>phone and 30x loupe,<br/>10 photographs per water"]
    E["Grey scale, 300 x 300 pixels,<br/>brightness normalised"]
    F["180 training images,<br/>120 test images"]
    G["CNN: 2 convolutional and<br/>3 fully connected layers,<br/>10 runs of 200 epochs"]
    H["Class predicted for each test image,<br/>compared with its cluster class"]
    A --> B --> C
    A --> D --> E --> F --> G
    C -->|labels| G
    G --> H
```

### Class labels

The six classes come from the water measurements, not from the images. The CLARA clustering algorithm grouped the samples using thirteen standardised parameters, and Figure 6 of the paper shows the result on the first two principal components. The groups hold 12, 1, 3, 6, 6 and 2 samples (counted from `cluster_chemistry_result.csv`). Class 2 is therefore a single water, an untreated private well in Genoa Township.

<p align="center">
  <img src="docs/assets/fig6_cluster_map.jpg" width="760" alt="Scatter plot of the 30 waters on the first two principal components, coloured by six clusters, with a residue photograph beside most points.">
</p>

<p align="center"><sub>Figure 6 of the paper: cluster analysis of the measured water chemistry. &copy; The Royal Society of Chemistry 2020, CC BY-NC 3.0.</sub></p>

### Image preparation

Photographs are cropped by hand to the drop, converted to grey scale, resized to 300 &times; 300 pixels, and normalised for brightness: `RGB_normalize.m` divides each colour channel by its sum over the image and rescales it, and `read_images_to_pkl.py` resizes the images, converts them to grey scale (weights 0.299, 0.587 and 0.114) and stores them in one pickle file.

### Network

The paper gives the number of layers and filters, and Figure SI-3 of its supplementary information gives the feature-map sizes and the layer widths (1600, 512, 32 and 6). The 10 &times; 10 kernels and the pooling of 5 are read from `CNN_main.py`, and the shapes below were confirmed on the saved networks in `models/` (849,950 parameters each).

| Stage | Operation | Output shape |
|:--|:--|:-:|
| Input | grey-scale image | 1 &times; 300 &times; 300 |
| Convolution 1 | 8 filters of 10 &times; 10, padding 2, ReLU, max-pooling 5 | 8 &times; 59 &times; 59 |
| Convolution 2 | 16 filters of 10 &times; 10, padding 2, ReLU, max-pooling 5 | 16 &times; 10 &times; 10 |
| Flatten | reshape to a vector | 1600 |
| Fully connected 1 | 1600 &rarr; 512, ReLU | 512 |
| Fully connected 2 | 512 &rarr; 32, ReLU | 32 |
| Output | 32 &rarr; 6 | 6 |

### Training

Training uses stochastic gradient descent without momentum, a learning rate of 10<sup>&minus;4</sup>, batches of five images and a cross-entropy loss. Images are drawn with probabilities that start equal. After each step the probability of an image that was classified correctly is multiplied by 0.95 and that of a wrong one by 1.05, and the probabilities are clipped to between 0.75 and 1.25 times the uniform value and renormalised. One epoch is the number of training images divided by five (36 iterations for 180 images). Ten independent networks were trained for 200 epochs each, and the test accuracy was recorded for every epoch.

## Data

**Water samples.** Thirty tap-water samples were collected across southern Michigan. Their chemistry was measured by standard methods, and cluster analysis assigned them to six groups of similar chemistry. `cluster_chemistry_result.csv` holds the result: one class label from 1 to 6 per line, one line per sample.

<p align="center">
  <img src="docs/assets/fig3_residues.jpg" width="760" alt="A grid of round dried-drop photographs on dark blue aluminium, arranged under headings for minimally treated groundwater, lime softened, ion exchange, untreated groundwater, reverse osmosis and two surface-water groups.">
</p>

<p align="center"><sub>Figure 3 of the paper: residues of freshly collected Michigan tap waters, grouped by treatment (24&ndash;25 &deg;C, 52% relative humidity). &copy; The Royal Society of Chemistry 2020, CC BY-NC 3.0.</sub></p>

**Images.** Each water gave ten photographs of its coffee-ring residue: five from the fresh sample and five after storage at 4 &deg;C. The paper states that the first three replicates of each condition were used for training (180 images) and the last two for testing (120 images). The photographs are stored in four folders:

| Folder | Content | Images |
|:--|:--|:-:|
| `training_raw` | training images, not normalised | 180 |
| `testing_raw` | test images, not normalised | 120 |
| `training` | training images after `RGB_normalize.m` | 180 |
| `testing` | test images after `RGB_normalize.m` | 120 |

The label files are expanded to one label per image by `load_train_data.py` and `load_test_data.py`. This fixes the image numbering: replicates of one sample are consecutive, samples follow the order of the label file, and the images of the second condition follow those of the first.

**Availability.** The photographs are not in this repository, and the Zenodo archive does not contain them. The Google Drive link recorded in `Images_share_link` returned a 404 error on 6 December 2026. The class labels, the trained networks and the per-epoch test results are available in both places.

## Installation

```bash
git clone https://github.com/xiaoyanLi629/CNN_coffee_ring_effect.git
cd CNN_coffee_ring_effect
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn torch "pillow<10"
```

The paper reports Python 3.6.4 for its image analysis. The saved networks were loaded and checked with Python 3.9 and PyTorch 2.7.1 while this README was prepared. `RGB_normalize.m` needs MATLAB. Pillow is pinned below version 10 because `read_images_to_pkl.py` calls `PIL.Image.ANTIALIAS`, which later versions removed (replace it with `PIL.Image.LANCZOS` to use a current Pillow).

## Usage

The scripts read and write in the working directory, so run them from the repository root after copying the files they need out of `models/`, `test_accuracy_10_models/` and `Miss_classify_results/`. The workflow below requires the photographs.

1. Normalise the images with `RGB_normalize.m`. The loop runs over `1:120`; change the bound to 180 for the training folder.
2. Convert each folder to a pickle file with `python read_images_to_pkl.py`. It asks for the number of images, the folder, the image format, the resized width and height (300 and 300) and the output name.
3. Train with `python CNN_main.py`. It asks for a model name and saves `<name>.pkl`, `test_accuracy_<name>_.csv` and `mis_classify_<name>_.csv`. Run it ten times with different names. See [Reproducibility notes](#reproducibility-notes) for the files it reads by default.
4. Analyse the ten runs with the scripts below.
5. Evaluate a saved network with `python main_test.py`, which writes a confusion matrix. The network is chosen by the `model_name` line in the file, which is set to `1.pkl`.

| Script | What it does | Output |
|:--|:--|:--|
| `accuracy_box_plot.py` | box plot of the test accuracy over the last 100 epochs of each of the ten networks | `Test accuracy figure.jpg` |
| `class_accuracy_box_plot.py` | box plot of the accuracy of each class over the ten networks | `Test accuracy of each class.jpg` |
| `classification_result_analysis.py` | accuracy of each class, and how often each test image is misclassified | `Test accuracy of each class.jpg`, `Mis-classification percentage color class.jpg` and a version without images that are never misclassified |
| `testing_acc_plot.py` | test accuracy against epoch for one run | figure on screen |
| `main_test.py` | confusion matrix of one saved network on the 120 test images | `<model>_confusion_matrix.jpg` |
| `image_projection.py` | first-layer feature maps of each network for every training image | `Projection_images/` |

The helper modules used by `CNN_main.py` are `load_train_data.py` and `load_test_data.py` (read a pickle file and the label file), `test_images.py` (accuracy and loss on a set of images), and `model_result.py` and `misclassify_class.py` (lists of misclassified images and the accuracy of each class).

## Results

The two figures below are the repository&rsquo;s own plots: the test accuracy of the ten independent networks over their last 100 epochs, and the confusion matrix of the first network on the 120 test images.

<table>
<tr>
<td align="center"><img src="result_images/Test%20accuracy%20figure_600_dpi.jpg" width="380" alt="Box plots of test accuracy for ten CNN models, with values between about 70% and 83%."><br><sub>Test accuracy of ten networks, last 100 epochs</sub></td>
<td align="center"><img src="result_images/1_confusion_matrix.jpg" width="380" alt="Six-by-six confusion matrix of the first network. The diagonal holds 42, 2, 10, 20, 20 and 7 images."><br><sub>Confusion matrix of the first network</sub></td>
</tr>
</table>

The repository&rsquo;s tables hold the numbers behind these figures. The mean test accuracy over the last 100 epochs of the ten networks is 76.7%, with a standard deviation of 3.0 across the ten per-network means; this is the 76.7 &plusmn; 3.0% reported in the paper. The confusion matrix of the first network has 101 of 120 test images (84.2%) on its diagonal. The abstract gives about 80% as the summary figure. Per class, averaged over the last 100 epochs of the ten networks:

| Class | Samples | Test images | Mean accuracy |
|:-:|:-:|:-:|:-:|
| 1 | 12 | 48 | 83.7% |
| 2 | 1 | 4 | 42.4% |
| 3 | 3 | 12 | 84.5% |
| 4 | 6 | 24 | 75.1% |
| 5 | 6 | 24 | 76.7% |
| 6 | 2 | 8 | 46.0% |

These numbers can be recomputed without the photographs. Run the following from the repository root:

```python
import numpy as np

labels = np.loadtxt("cluster_chemistry_result.csv", dtype=int, encoding="utf-8-sig")
test_class = np.tile(np.repeat(labels, 2), 2)    # class of each of the 120 test images

acc = np.stack([
    np.loadtxt(f"test_accuracy_10_models/test_accuracy_{i}_.csv", delimiter=",")
    for i in range(1, 11)
])
last100 = acc[:, -100:]                           # last 100 epochs of each network
per_net = last100.mean(axis=1)
print(f"mean {last100.mean():.1f}%, SD of the ten network means {per_net.std(ddof=1):.1f}")

wrong = np.zeros(7)
for i in range(1, 11):
    path = f"Miss_classify_results/mis_classify_{i}_.csv"
    mis = np.loadtxt(path, delimiter=",").astype(int)[:, -100:]
    for k in mis[mis > 0]:                        # 1-based numbers of misclassified images
        wrong[test_class[k - 1]] += 1
for c in range(1, 7):
    n = (test_class == c).sum()
    acc_c = 100 * (1 - wrong[c] / (n * 1000))
    print(f"class {c}: {n} test images, accuracy {acc_c:.1f}%")
```

Reading the confusion matrix: six of the 48 class 1 images and two of the four class 2 images were misclassified. Classes 4 and 5, which the authors describe as mostly minimally treated and untreated groundwaters, were confused with each other and with class 1. The authors report that classes 1, 3, 4 and 5 reach around 80% and classes 2 and 6 only 40&ndash;50% because they hold few samples (Figure SI-6), and that images with an atypical pattern, such as two images of MSU residence hall water with a central clearing, were misclassified most often.

## What this does and does not show

The paper&rsquo;s own statements of scope and limits are:

- The authors describe the work as a proof of concept, and write that a larger dataset would be needed to train the model for higher accuracy.
- Class 1 has the most images (48 of the 120 test images), and the authors note that the model is therefore skewed toward predicting class 1 more accurately. Classes 2 and 6 rest on one and two waters.
- The six classes are groups of waters with similar measured chemistry, found by cluster analysis. The network predicts a class, not a concentration or a contaminant.
- The authors report batch-to-batch variation in the low-cost aluminium, effects of temperature and humidity, and changes in several waters after two months of storage. Fresh and stored images were pooled for training. They write that additional work is required to identify an appropriate substrate.
- The supplementary information notes that broader use would need controlled temperature, humidity and substrate, or a library or training set that covers their variation.

## Repository layout

```text
.
├── CNN_main.py                         network definition and training loop
├── read_images_to_pkl.py               images to one pickle file
├── RGB_normalize.m                     MATLAB brightness normalisation
├── load_train_data.py, load_test_data.py, test_images.py,
│   model_result.py, misclassify_class.py   helpers used by CNN_main.py
├── train_folder.py, test_folder.py     folder-name helpers (their calls in CNN_main.py are commented out)
├── accuracy_box_plot.py, class_accuracy_box_plot.py,
│   classification_result_analysis.py, testing_acc_plot.py   result analysis
├── main_test.py                        confusion matrix of a saved network
├── image_projection.py                 first-layer feature maps
├── cluster_chemistry_result.csv        the 30 class labels
├── Images_share_link                   link to the photographs (no longer resolves)
├── models/                             1.pkl to 10.pkl, whole PyTorch modules, weights after the last epoch
├── test_accuracy_10_models/            test accuracy at each of the 200 epochs of each run
├── Miss_classify_results/              numbers of the misclassified test images at each of the 200 epochs of each run
├── result_images/                      figures produced by the analysis scripts (Confusion_matrix_total.jpg
│                                       merges the ten confusion matrices with an online image-merging tool)
├── docs/assets/                        images used in this README
└── LICENSE
```

## Reproducibility notes

- **No photographs.** Without the images, the networks cannot be retrained or re-tested from the public record. No random seed is set in the code.
- **Shipped settings.** Some settings in the code differ from the paper's description; the paper is the reference for the reported experiments. By default `CNN_main.py` reads `training_table_1.pkl`, `testing_table_1.pkl` and `test_cluster_chemistry_result.csv`, and none of these is in the repository. `main_test.py`, `class_accuracy_box_plot.py` and `classification_result_analysis.py` read a label file of the same name.
- **Loading the saved networks.** The files in `models/` are whole PyTorch modules. On PyTorch 2.7.1, `torch.load` rejects them by default, and `main_test.py` needs `torch.load(model_name, weights_only=False)`. Load them only from this repository or another source you trust.
- **Output names.** `class_accuracy_box_plot.py` and `classification_result_analysis.py` both write `Test accuracy of each class.jpg`, so the second overwrites the first. `result_images/Test accuracy of each class.jpg` is the scatter plot from `classification_result_analysis.py`.

## Citation

If you use this code or the trained networks, please cite the paper:

```bibtex
@article{li2020tap,
  author    = {Li, Xiaoyan and Sanderson, Alyssa R. and Allen, Selett S. and Lahr, Rebecca H.},
  title     = {Tap water fingerprinting using a convolutional neural network built from images of the coffee-ring effect},
  journal   = {Analyst},
  year      = {2020},
  volume    = {145},
  number    = {4},
  pages     = {1511--1523},
  publisher = {The Royal Society of Chemistry},
  doi       = {10.1039/C9AN01624D}
}
```

The code and archive are also on Zenodo: [10.5281/zenodo.3550247](https://doi.org/10.5281/zenodo.3550247) (release v1.0.1).

## License

The code and data files are released under the [MIT License](LICENSE). Figures 2, 3 and 6 in `docs/assets/` are reproduced from the paper, &copy; The Royal Society of Chemistry 2020, under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/), and are not covered by the MIT License.

Questions about the code are welcome as [GitHub issues](https://github.com/xiaoyanLi629/CNN_coffee_ring_effect/issues). More about the project, including the paper&rsquo;s figures and limits, is on the [project page](https://lixiaoyan629.com/projects/analyst/).
