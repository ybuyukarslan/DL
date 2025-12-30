# Christmas Image Classification using VGG16 (PyTorch)

This repository contains a PyTorch-based image classification project for an 8-class Christmas-themed image dataset.
A pretrained VGG16 network is used as a feature extractor and fine-tuned with a custom classifier head.

The project includes dataset handling, model training, validation, and CSV-based evaluation.

---

## Repository Structure

.
├── data.py
├── model.py
├── run.py
├── eval_snipped.py
├── model.pkl
│
├── data/
│   ├── train/
│   │   ├── christmas_cookies/
│   │   ├── christmas_presents/
│   │   ├── christmas_tree/
│   │   ├── fireworks/
│   │   ├── penguin/
│   │   ├── reindeer/
│   │   ├── santa/
│   │   └── snowman/
│   │
│   └── val/
│       ├── christmas_cookies/
│       ├── christmas_presents/
│       ├── christmas_tree/
│       ├── fireworks/
│       ├── penguin/
│       ├── reindeer/
│       ├── santa/
│       └── snowman/
│
└── my_test_set/
    ├── val.csv
    └── data/
        └── val/
            ├── 0.png
            ├── 1.png
            ├── 2.png
            └── ...


---

## Dataset Description

### Training Dataset

The training dataset is located under `data/train/` and is organized into class-specific folders.
Each folder represents one of the eight target classes.

When `training=True`, class labels are automatically inferred from the folder names.

### Validation Dataset

The validation dataset is stored separately under `data/val/` and follows the same folder structure as the training dataset.
It is used during training to monitor model performance.

### Test / Evaluation Dataset

The evaluation dataset is separated from training and validation data.
Test images are stored in `my_test_set/data/val/` and labeled via a CSV file.

The CSV file `my_test_set/val.csv` follows the format:

id,label
0,3
1,7
2,1

The image index must correspond exactly to the CSV id.

---

## Model Architecture

The model is implemented in `model.py`.

- Backbone: VGG16 pretrained on ImageNet
- Feature extractor layers are frozen initially
- Custom classifier head:

Linear(25088 → 512)  
ReLU  
Dropout(0.5)  
Linear(512 → 64)  
ReLU  
Linear(64 → 8)

---

## Training Procedure

Training is performed using `run.py`.

- Training data: `data/train`
- Validation data: `data/val`
- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 1e-4
- Epochs: 5
- Fine-tuning: last five convolutional layers of VGG16 are unfrozen

The model achieving the best validation accuracy is saved as:

model.pkl

To start training:

python run.py

---

## Evaluation

Evaluation is performed using `eval_snipped.py`.

- Loads the trained model from `model.pkl`
- Uses CSV-based ground truth labels
- Runs on CPU or GPU automatically
- Outputs overall classification accuracy

To evaluate the model:

python eval_snipped.py

---

## Training / Validation Accuracy

### Accuracy
![Accuracy Curve](Accuracy.png)


## Requirements

- Python 3.9 or higher
- PyTorch
- torchvision
- tqdm
- Pillow
- natsort

Install dependencies with:

pip install torch torchvision tqdm pillow natsort

---

## Author

Yasin Büyükarslan
