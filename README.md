# SVHN Digit Recognition

This project builds image classification models for the Street View House Numbers
(SVHN) single-digit dataset. The goal is to identify the digit shown in a
32x32 grayscale image using neural-network and convolutional neural-network
approaches.

## Project Contents

| File | Description |
| --- | --- |
| `cnn-svhn-street-view-housing-number-digit.ipynb` | CNN-focused notebook with multiple convolutional model iterations and accuracy/loss visualizations. |
| `Part 4.ipynb` | Neural-network project notebook with data import, preprocessing, model training, and evaluation plots. |
| `SVHN Digit Recognition FINAL.ipynb` | Final notebook with preprocessing, dense neural-network modeling, hyperparameter tuning, and evaluation. |

## Dataset

The notebooks expect the dataset file to be available locally as
`SVHN_single_grey1.h5`. The dataset is not committed to this repository because
the local file is larger than GitHub's standard file-size limit.

It contains:

| Split | Features | Labels |
| --- | --- | --- |
| Train | `X_train`: `(42000, 32, 32)` | `y_train`: `(42000,)` |
| Validation | `X_val`: `(60000, 32, 32)` | `y_val`: `(60000,)` |
| Test | `X_test`: `(18000, 32, 32)` | `y_test`: `(18000,)` |

Each image is a centered grayscale digit from the SVHN dataset.

## Approach

The notebooks explore the following workflow:

1. Load the HDF5 data with `h5py`.
2. Inspect dataset shape, label distribution, and sample images.
3. Normalize image pixel values for model training.
4. Convert labels to categorical format where needed.
5. Train neural-network models.
6. Train CNN models with convolution, pooling, dropout, and batch normalization.
7. Evaluate model performance on validation and test data.

## Reported Results

The CNN notebook reports stronger test-set performance after model iteration:

| Model Iteration | Test Accuracy |
| --- | ---: |
| Primary CNN | `10.02%` |
| CNN with batch normalization | `91.19%` |
| Deeper CNN | `94.38%` |

The final dense neural-network notebook reports:

| Dataset | Loss | Accuracy |
| --- | ---: | ---: |
| Train | `0.3055` | `90.82%` |
| Validation | `0.4288` | `88.43%` |
| Test | `0.7166` | `82.85%` |

## Environment

The notebooks were written for a Python notebook environment such as Google
Colab, Kaggle, or Jupyter.

Recommended packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn h5py tensorflow keras
```

Some notebooks include platform-specific file paths for Google Drive or Kaggle.
If running locally, keep `SVHN_single_grey1.h5` in the project root and update
any hard-coded paths to:

```python
h5py.File("SVHN_single_grey1.h5", "r")
```

## How to Run

1. Create and activate a Python environment.
2. Install the dependencies listed above.
3. Start Jupyter:

```bash
jupyter notebook
```

4. Place `SVHN_single_grey1.h5` in the project root.
5. Open `cnn-svhn-street-view-housing-number-digit.ipynb` to review the CNN
   experiments and best reported accuracy.
6. Open `Part 4.ipynb` for the smaller neural-network workflow.
7. Open `SVHN Digit Recognition FINAL.ipynb` for the final dense neural-network
   workflow.

## Notes

- The HDF5 dataset is large, so avoid duplicating it unnecessarily.
- Training time depends heavily on whether TensorFlow can use GPU acceleration.
- For local runs, replace deprecated optimizer arguments such as `lr` with
  `learning_rate` if using newer TensorFlow/Keras versions.
