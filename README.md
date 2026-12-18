# Predicting Spotify track popularity from audio features

Bachelor’s thesis in Management Informatics, University of Bologna · Matilde Zoccolillo

Can a classifier distinguish popularity levels from the audio characteristics of a track? This project compares three approaches to the same multiclass prediction problem. The target is a popularity category (`popularity_class`), so the evaluation focuses on which categories the models can distinguish and which they confuse.

## What the pipeline does

1. **Prepare the data.** Clean the Spotify dataset and create training and test sets.
2. **Explore the training set.** Inspect class frequencies and relationships between popularity and features such as danceability, tempo, loudness and instrumentalness.
3. **Engineer features and tune the models.** Fit a random forest, a LightGBM classifier and a support vector machine on the training data.
4. **Compare predictions on held-out tracks.** Report accuracy, precision, recall and F1 by class. Plot a confusion matrix for each classifier and feature importance for the two tree-based models.

| Classifier | Hyperparameters explored |
| --- | --- |
| Random forest | Number of trees, maximum depth, minimum samples per split |
| LightGBM | Number of estimators, learning rate, maximum depth, number of leaves |
| Support vector machine | Regularization parameter C and linear, polynomial or RBF kernel |

## Code guide

Start with [main.py](main.py) for the full experiment. The individual steps are in [data_preprocessing.py](data_preprocessing.py), [eda.py](eda.py), [feature_engineering.py](feature_engineering.py), [hyperparameter_tuning.py](hyperparameter_tuning.py) and [model_test.py](model_test.py).

## Running the experiment

Use a local copy of the repository with the original `spotify_dataset_2022.csv` in the project root. Run the following command from that directory in a Python environment with the packages imported by the scripts, including pandas, Matplotlib, scikit-learn and LightGBM.

```bash
python3 main.py
```

The script uses relative paths and displays plots interactively. Some hyperparameter combinations train up to 1,000 trees, so running the full search can take time.

## Interpreting the results

Read overall accuracy alongside per-class recall. If one popularity category dominates the dataset, accuracy alone can hide poor performance on rarer classes. Compare the off-diagonal entries of the confusion matrices to identify systematic mistakes. Feature importance describes what a model used for prediction, not what caused a track to become popular.

