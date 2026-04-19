Titanic Survival Prediction – Random Forest Pipeline
Overview:
This project implements a robust machine learning pipeline to predict passenger survival on the Titanic dataset. It leverages Random Forest Classifiers with systematic preprocessing, feature engineering, and hyperparameter tuning to evaluate model performance.

Key Features:

1.Data Preprocessing
-Standardizes categorical values (e.g., sex).
-Imputes missing values for age, fare, and embarked using grouped medians and modes.
-Ensures consistent preprocessing across training and test sets.

2.Feature Engineering
-Constructs family_size from sibsp and parch.
-Bins age into categorical ranges (child, teen, adult, senior).
-Bins fare into quartiles.
-Applies one-hot encoding for embarked.

3.Model Training:
-Uses RandomForestClassifier with controlled hyperparameters (n_estimators, max_depth, min_samples_leaf).
-Performs a hyperparameter sweep across multiple values to compare train vs test accuracy.

4.Evaluation:
-Reports accuracy scores for both training and test sets.
-Identifies best-performing hyperparameter combinations.
-Visualizes train vs test accuracy curves across different n_estimators and max_depth values.

5.Results:
-Outputs a summary DataFrame of all hyperparameter combinations with corresponding accuracies.
-Prints the best training accuracy and best test accuracy achieved.
-Generates a plot comparing train and test accuracy trends.

6.How to Run:
-Place titanic_train.csv and titanic_test.csv in your working directory (e.g., /content/ for Colab).
-Run the script in a Python environment (Colab, Jupyter Notebook, or local setup).
-Review printed results and accuracy plots to analyze model performance.








