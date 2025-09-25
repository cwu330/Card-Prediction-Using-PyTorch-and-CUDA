# Card Prediction Using PyTorch and CUDA

This project is an image classification pipeline for playing cards using PyTorch, leveraging GPU acceleration via CUDA when available.

## Features
- Custom PyTorch `Dataset` for loading playing card images
- EfficientNet-based classifier using the `timm` library
- Training and validation loops with GPU support
- Visualization of training and validation loss
- Prediction and visualization of model outputs on test images
- Accuracy evaluation on validation and test sets

## How It Uses CUDA
- The script automatically detects if a CUDA-enabled GPU is available:
  ```python
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  model.to(device)
  images, labels = images.to(device), labels.to(device)
  ```
- If a compatible NVIDIA GPU and CUDA drivers are installed, all model computations and tensor operations are performed on the GPU, greatly accelerating training and inference.
- If no GPU is available, the code runs on CPU without modification.

## Folder Structure
```
Card Prediction/
├── card_prediction_pytorch_cuda.py
├── requirements.txt
├── README.md
└── card-dataset/
    ├── train/
    ├── valid/
    └── test/
```

## Setup Instructions
1. **Install Python packages:**
   ```
   pip install -r requirements.txt
   ```
2. **Prepare your dataset:**
   - You can create your own dataset, but for easy use, you cna download my card dataset from my kaggle: https://www.kaggle.com/datasets/cwu240/card-dataset/data
3. **Run the script:**
   ```
   python card_prediction_pytorch_cuda.py
   ```

## Code Overview
- **Imports:** Loads all necessary libraries for deep learning, data handling, and visualization.
- **Dataset Class:** `PlayingCardDataset` wraps the image folder structure for PyTorch compatibility.
- **Transforms:** Images are resized and converted to tensors for model input.
- **Model:** `SimpleCardClassifer` uses EfficientNet-B0 as a feature extractor and a custom classifier head for 53 card classes.
- **Training Loop:** Trains the model for a set number of epochs, printing loss and accuracy for each epoch.
- **Visualization:** Plots training and validation loss curves.
- **Prediction:** Functions for preprocessing images, making predictions, and visualizing results.
- **Accuracy Evaluation:** Calculates and prints accuracy on validation and test sets.

## Important Notes
- **CUDA Support:**
  - Make sure you have the correct NVIDIA drivers and CUDA toolkit installed for your GPU.
  - Install the PyTorch version matching your CUDA toolkit (see https://pytorch.org/get-started/locally/).
- **Dataset Format:**
  - Images should be organized in subfolders by class, e.g. `card-dataset/train/ace_of_spades/1.jpg`.
- **Model Customization:**
  - You can change the model architecture or hyperparameters as needed for your dataset.

## Troubleshooting
- If you see `cpu` instead of `cuda:0`, check your CUDA installation and PyTorch version.
- If you get file or folder errors, verify your dataset paths and structure.
- For package errors, ensure all dependencies in `requirements.txt` are installed.

## References
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [timm Library](https://github.com/huggingface/pytorch-image-models)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)

---
Feel free to modify the code and README for your specific use case or dataset!