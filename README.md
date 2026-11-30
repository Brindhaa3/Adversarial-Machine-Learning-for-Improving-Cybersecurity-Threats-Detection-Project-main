# Adversarial Machine Learning for Intrusion Detection

This project classifies network records in NSL-KDD as **normal (0)** or **attack (1)**, then tests how the Fast Gradient Sign Method (FGSM) affects the models.

## Correction to the earlier version
The earlier code gave 42 column names to raw data with 43 values per row. As a result, the difficulty score was used as the target and the attack name was included as an input. Earlier results and findings are not valid.

`05_adversarial_attacks/ids_fgsm.py` is the corrected version, prepared with AI assistance. Other training, evaluation, attack and dashboard files are from the earlier version and have not been corrected.

## Method
- **Data:** `KDDTrain+.txt` (125,973 rows) for training and `KDDTest+.txt` (22,544 rows) for testing
- **Inputs:** 41 original features. `attack` and `difficulty` are excluded
- **Preprocessing:** min-max scaling for numeric features and one-hot encoding for categorical features, fitted on training data only (122 inputs)
- **Models:** Random Forest (100 trees), a neural network (one hidden layer of 64 units), and the same network with adversarial training (FGSM, epsilon 0.1)
- **Attack:** FGSM changes only continuous numeric features. Changed values are clipped to the 0-1 range
  - Each neural network is attacked using its own gradients
  - Random Forest is tested with examples generated from the normal neural network (transfer test)

## Results
From a run in Google Colab.

| Model | Test data | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random Forest | Clean | 76.49% | 96.70% | 60.78% | 74.64% |
| Neural network | Clean | 78.93% | 96.75% | 65.18% | 77.89% |
| Adversarially trained network | Clean | 76.21% | 92.06% | 63.70% | 75.29% |
| Neural network | FGSM 0.01 | 76.62% | 94.26% | 62.74% | 75.34% |
| Adversarially trained network | FGSM 0.01 | 76.08% | 92.03% | 63.47% | 75.13% |
| Random Forest | Transfer 0.01 | 72.75% | 94.08% | 55.63% | 69.92% |
| Neural network | FGSM 0.05 | 43.52% | 50.34% | 58.40% | 54.07% |
| Adversarially trained network | FGSM 0.05 | 75.42% | 91.75% | 62.43% | 74.31% |
| Random Forest | Transfer 0.05 | 57.89% | 65.41% | 55.21% | 59.88% |
| Neural network | FGSM 0.1 | 28.12% | 39.48% | 49.27% | 43.83% |
| Adversarially trained network | FGSM 0.1 | 74.89% | 91.48% | 61.63% | 73.64% |
| Random Forest | Transfer 0.1 | 56.83% | 64.33% | 54.23% | 58.85% |

## Observations
- At epsilon 0.1, the neural network's accuracy fell from 78.93% to 28.12%.
- With adversarial training, accuracy at epsilon 0.1 was 74.89%. Accuracy on clean data was 76.21%.
- Recall on clean data is about 61-65%, so many attacks are missed.

## Limitations
- The changed samples may not represent possible real network traffic.
- Only FGSM and one random seed were tested.
- Random Forest scores, especially under the transfer test, differed noticeably between two runs in different environments. The cause was not investigated.
- The Random Forest and neural network attack tests differ, so they do not show which model type is more robust.
- The dashboard shows simulated threats. It is not connected to these models.

## How to run
From the project's main folder:

```
pip install numpy pandas scikit-learn torch
python 05_adversarial_attacks/ids_fgsm.py 02_data
```

The script prints the results and saves them to `results.csv`. Scores may differ between environments.
