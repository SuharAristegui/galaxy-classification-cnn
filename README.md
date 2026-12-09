# Galaxy Morphology Classification with CNNs

Predicting the morphology of galaxies from images with convolutional neural networks in **PyTorch**, using the [Galaxy Zoo – The Galaxy Challenge](https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge) dataset from Kaggle.

We compare two models: a VGG-style CNN trained from scratch and a ResNet-18 fine-tuned from ImageNet weights.

## The problem

Each galaxy image comes with **37 values** instead of a single label. They are the share of Galaxy Zoo volunteers who gave each answer to a decision tree of **11 questions** (smooth or with features? edge-on disk? bar? spiral arms? how many?…). A galaxy can be, for example, 60% "smooth" and 40% "features/disk".

This makes it a **multi-output regression** problem: the network predicts the 37 probabilities and is trained with an MSE loss.

## Approach

### Data
- 61,578 labelled training images (`images_training_rev1` + `training_solutions_rev1.csv`).
- Split: 39,410 train / 9,852 validation / 12,316 test (fixed seed).
- Preprocessing: resize to 128×128 and normalize with ImageNet mean/std.
- A custom PyTorch `Dataset` (`GalaxyDataset`) pairs each image with its 37 target values.

### Output normalization
The 37 outputs are grouped by question, and each group goes through **divisive normalization with rectification**:

$$\hat{p}_i = \frac{\max(z_i, 0)}{\sum_{j \in q} \max(z_j, 0) + \epsilon}$$

This makes the answers to each question add up to 1, as they do in the labels, and lets the network predict exact zeros.

### Metrics
- **MSE / RMSE** between the predicted and true probabilities. MSE is the training loss; RMSE is on the same 0–1 scale as the probabilities and was the Kaggle metric.
- **Per-question accuracy**: how often the most likely predicted answer matches the volunteers' most voted answer, averaged over the 11 questions. It is easier to interpret than RMSE.

### Models

**1. VGG-style CNN (from scratch)**
- 3 blocks of 2 conv layers each (3×3, `same` padding), with ReLU and 2×2 max pooling after each block. The blocks have 128, 64 and 128 filters.
- Fully connected layers 32768 → 128 → 37.
- Adam, lr = 1e-3, batch size 128, trained for 10 and 20 epochs.

**2. ResNet-18 (fine-tuning)**
- Pretrained on ImageNet (`torchvision`), with the last layer replaced by a 37-output linear layer.
- Adam, lr = 1e-4 (low, so the pretrained weights don't change too abruptly), batch size 128, full fine-tuning of all layers, trained for 10 and 20 epochs.

## Results (test set)

Per-question accuracy on the 12,316 test images:

| Model | 10 epochs | 20 epochs |
|-------|-----------|-----------|
| VGG-style CNN (from scratch) | 67.81% | 68.48% |
| ResNet-18 (fine-tuned) | 67.34% | **70.84%** |

At 10 epochs, the test RMSE was 0.2268 for the VGG-style CNN and 0.2225 for ResNet-18.

### What the training curves show
- **ResNet-18 gets the best result (70.84%), but it overfits.** Its training loss keeps falling and training accuracy keeps rising, while validation loss and accuracy jump up and down from one epoch to the next with no clear improvement. It would likely benefit from stronger regularization, data augmentation or partial fine-tuning.
- **The VGG-style CNN learns more steadily.** Its training and validation curves stay close until around epoch 8, when they start to separate slightly. Going from 10 to 20 epochs only adds 0.7 points, so it seems close to the limit of its capacity, and fewer epochs would probably be enough.
- **Downsizing the images may cost accuracy.** Reducing them from 424×424 to 128×128 made training feasible on Colab, but probably limits how much fine detail, such as spiral arms, the models can see.

## How to run

The notebook is meant to run on **Google Colab** with a GPU.

The dataset is downloaded automatically from Kaggle inside the notebook.

1. Create a [Kaggle](https://www.kaggle.com) account and accept the rules on the [competition page](https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge/rules). Without this step the download fails.
2. In Kaggle, go to *Settings → API → Create New Token*. This downloads a `kaggle.json` file.
3. Open `ProyectoGalaxias.ipynb` in Colab and select a GPU runtime (*Runtime → Change runtime type*).
4. Run all cells. When asked, upload your `kaggle.json`. The notebook then downloads and extracts the training images and labels (about 1 GB).

The notebook also mounts Google Drive, only to save the trained model (`galaxy_model.pth`).

The saved outputs in the notebook come from the 10-epoch run. To reproduce the 20-epoch results, set `epochs = 20` in the two training cells (VGG-style CNN and ResNet-18).

To run it locally instead, install the dependencies with `pip install -r requirements.txt kaggle`, put `kaggle.json` in `~/.kaggle/`, and remove the Google Drive and `files.upload()` parts.

## Repository contents

```
.
├── ProyectoGalaxias.ipynb   # Full notebook: data, models, training and evaluation
├── docs/
│   └── report_es.pdf        # Project report (Spanish)
├── requirements.txt
└── README.md
```

📄 **Full project report (Spanish):** [docs/report_es.pdf](docs/report_es.pdf), with the training curves for both models.

The dataset and the trained weights are not included. The data comes from the Kaggle competition and is downloaded by the notebook itself.

The notebook comments are in Spanish.

## Context

Course project for *Aprendizaje Automático y Redes Neuronales* (AARN), Artificial Intelligence degree, EHU/UPV, Faculty of Informatics, Donostia.

**Authors:** Suhar Aristegui, Alain Souto and Iker Vicente

## References

- Willett et al. (2013), *Galaxy Zoo 2: detailed morphological classifications for 304,122 galaxies from the Sloan Digital Sky Survey*. [arXiv:1308.3496](https://arxiv.org/abs/1308.3496)
- Dieleman, Willett & Dambre (2015), *Rotation-invariant convolutional neural networks for galaxy morphology prediction*. [arXiv:1503.07077](https://arxiv.org/abs/1503.07077)
- He et al. (2016), *Deep Residual Learning for Image Recognition*.
- Simonyan & Zisserman (2014), *Very Deep Convolutional Networks for Large-Scale Image Recognition*.
