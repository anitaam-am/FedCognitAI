FedCognitAI

Federated Learning for Cognitive Diagnosis Prediction

1. Project Overview

FedCognitAI is an educational machine learning project that predicts a participant’s cognitive diagnosis at their next recorded visit using longitudinal data from the Alzheimer’s Disease Neuroimaging Initiative (ADNI).

The project implements and compares two machine learning approaches:

* Centralized Machine Learning
* Federated Learning using the Federated Averaging (FedAvg) algorithm

The main objective is to investigate whether federated learning can achieve predictive performance comparable to centralized machine learning in a simulated multi-client environment.

2. Dataset

The project uses longitudinal data from the Alzheimer’s Disease Neuroimaging Initiative (ADNI).

The prediction task involves three diagnosis classes:

* CN: Cognitively Normal
* MCI: Mild Cognitive Impairment
* AD: Alzheimer’s Disease

Selected Features

The following five features are used:

* Age
* Years of Education
* MMSE Score
* Gender
* Current Diagnosis

Target Variable

The target variable represents the diagnosis recorded at the participant’s next eligible visit.

The next diagnosis is identified by sorting participant records chronologically and selecting the subsequent valid diagnosis for each participant.

The prediction task does not represent a fixed-time prediction horizon. The time between consecutive visits varies across participants.

3. Project Architecture

3.1 Centralized Model

* Algorithm: SGDClassifier
* Loss Function: Log Loss
* Regularization: L2
* Numerical Preprocessing: Median Imputation and Standardization
* Categorical Preprocessing: Most Frequent Imputation and One-Hot Encoding
* Maximum Iterations: 20

3.2 Federated Model

* Algorithm: SGDClassifier
* Aggregation Algorithm: FedAvg
* Number of Clients: 3
* Communication Rounds: 20
* Local Epochs: 1
* Aggregation: Weighted Average of Model Coefficients and Intercepts

Three clients are simulated by dividing training participants into separate groups.

Each client trains a local model using its assigned participant data. The local model parameters are then aggregated to update the global model.

The aggregation follows the FedAvg principle:

[
w_{global}=\sum_{k=1}^{K}\frac{n_k}{N}w_k
]

Where:

* K represents the number of clients.
* n_k represents the number of training samples at client k.
* N represents the total number of training samples.
* w_k represents the local model parameters.

4. Data Processing

The project includes the following data preparation steps:

* Dataset inspection and quality assessment
* Missing-value analysis
* Participant demographic integration
* Demographic conflict investigation
* Data cleaning and preprocessing
* Feature preparation
* Chronological ordering of participant visits
* Next-visit diagnosis target generation
* Same-day visit conflict handling
* Participant-level train/test splitting
* Federated client assignment

Participant-Level Data Separation

The dataset is divided into training and testing sets using GroupShuffleSplit.

* Training proportion: 80%
* Testing proportion: 20%
* Random State: 42

Participants are assigned entirely to either the training or testing dataset.

This prevents the same participant from appearing in both datasets and reduces participant-level data leakage.

5. Model Evaluation

Both models are evaluated using the following metrics:

* Accuracy
* Macro Precision
* Macro Recall
* Macro F1-score
* Confusion Matrix
* Classification Report

The evaluation is performed on the same held-out test dataset.

6. Experimental Results

The final test dataset contains 2,637 records.

6.1 Centralized vs Federated Performance

Metric	Centralized	Federated
Accuracy	0.9162	0.9162
Macro Precision	0.9286	0.9286
Macro Recall	0.8963	0.8963
Macro F1-score	0.9091	0.9091

Both models achieved identical class predictions on all 2,637 test samples.

However, their predicted probabilities and learned coefficients were not identical.

* Prediction Agreement: 100%
* Mean Absolute Probability Difference: 0.00545
* Maximum Probability Difference: 0.07240

These results indicate identical predicted classes on the test dataset, not identical model parameters.

6.2 Persistence Baseline Evaluation

A persistence baseline was implemented to provide a simple reference for evaluating the machine learning models.

The baseline predicts that the participant’s current diagnosis will remain unchanged at the next recorded visit.

Metric	Baseline	Centralized	Federated
Accuracy	0.9173	0.9162	0.9162
Macro Precision	0.9310	0.9286	0.9286
Macro Recall	0.8972	0.8963	0.8963
Macro F1-score	0.9105	0.9091	0.9091

The persistence baseline achieved slightly higher scores across all four evaluation metrics.

The observed differences were small:

* Accuracy difference (Centralized - Baseline): -0.00114
* Macro F1 difference (Centralized - Baseline): -0.00141

6.3 Participant-Level Bootstrap Analysis

A participant-level bootstrap analysis was conducted to examine the uncertainty of the performance differences between the centralized model and the persistence baseline.

The analysis used:

* 2,000 bootstrap resamples
* Random seed: 42
* Participant-level resampling
* 95% percentile confidence intervals

Results:

Metric Difference	Observed Difference	95% Confidence Interval
Accuracy	-0.00114	[-0.00358, 0.00000]
Macro F1	-0.00141	[-0.00459, 0.00000]

Both confidence intervals include zero at the upper boundary.

Therefore, the bootstrap analysis does not establish a clear statistically significant performance difference between the centralized model and the persistence baseline.

6.4 Baseline Error Analysis

A comparison of individual predictions was also performed.

Result	Number of Samples
Both approaches predicted correctly	2,416
Both approaches predicted incorrectly	218
Errors corrected by the ML model	0
New errors introduced by the ML model	3

The machine learning models did not correct any baseline errors in the test dataset.

The three differing predictions were all cases where the persistence baseline was correct and the machine learning models were incorrect.

6.5 Diagnosis Transition Analysis

The transition between current and next-visit diagnoses was examined on the test dataset.

The following table presents the row percentages:

Current Diagnosis	Next AD	Next CN	Next MCI
AD	98.13%	0.00%	1.87%
CN	0.47%	93.35%	6.19%
MCI	9.01%	3.15%	87.84%

These results show that the current diagnosis frequently remains unchanged at the next recorded visit.

This helps explain the strong performance of the persistence baseline.

7. Temporal Analysis of Follow-up Visits

The time interval between consecutive eligible visits was analyzed to understand the temporal characteristics of the prediction task.

The modeling dataset contains 12,762 samples.

7.1 Visit Interval Statistics

Statistic	Days
Mean	349.39
Median	335
Minimum	1
Maximum	4,142
25th Percentile	176
75th Percentile	391
90th Percentile	721
95th Percentile	875

7.2 Visit Interval Distribution

Visit Interval	Number of Samples	Percentage
1-90 days	1,641	12.86%
91-180 days	1,796	14.07%
181-365 days	4,586	35.94%
More than 365 days	4,739	37.13%

The follow-up intervals vary substantially across participants.

Consequently, the model predicts the next recorded diagnosis rather than a diagnosis within a fixed period.

8. Interactive Application

The project includes an interactive Streamlit application with three main sections.

Prediction

Users can enter patient-related features and obtain predictions from both the centralized and federated models.

The application displays:

* Centralized model prediction
* Federated model prediction
* Class probability estimates
* Prediction agreement

Model Comparison

This section presents:

* Performance metrics
* Comparative performance charts
* Prediction agreement
* Probability differences

About Project

This section provides information about:

* Project architecture
* Machine learning methods
* Federated learning configuration
* Diagnosis classes
* Implementation notes and limitations

9. Technologies

The project uses the following technologies:

* Python 3.12.4
* Pandas 3.1.2
* NumPy 2.5.5
* Scikit-learn 1.9.1
* Joblib 1.6.0
* Streamlit 1.68.0
* Altair 6.4.0

10. Installation and Execution

Install Dependencies

Clone the repository:

git clone https://github.com/anitaam-am/FedCognitAI.git

Navigate to the project directory:

cd FedCognitAI

Install the required dependencies:

pip install -r requirements.txt

Data and Model Requirements

The original ADNI datasets, generated CSV files, and trained model artifacts are not included in the GitHub repository.

The required data must be obtained separately through the appropriate ADNI access process.

The data preparation scripts must be used to generate the modeling dataset, training dataset, and testing dataset.

The training scripts generate the centralized and federated model artifacts.

Train Models

After preparing the required training and testing datasets, run:

python train_centralized_model.py
python train_federated_model.py

Compare Models

Run the comparison script:

python compare_models.py

Launch the Application

After the required model artifacts and comparison files have been generated:

streamlit run app.py

11. Limitations

The project has several limitations:

* Federated clients are simulated locally and do not represent independent hospitals.
* Data preprocessing is currently performed centrally before federated training.
* The project does not implement actual communication between independent institutions.
* The prediction target represents the next recorded visit, not a fixed-time clinical outcome.
* Follow-up intervals vary considerably across participants.
* The persistence baseline slightly outperformed both machine learning models on the current test dataset.
* The current experiments do not establish predictive superiority of the machine learning models over the baseline.
* External validation on an independent dataset has not been performed.
* Model predictions are not intended for clinical diagnosis.

12. Future Improvements

Potential future improvements include:

* Testing different federated learning configurations.
* Investigating alternative machine learning algorithms.
* Evaluating the impact of missing demographic and cognitive information.
* Exploring different temporal prediction horizons.
* Improving performance beyond the persistence baseline.
* Investigating non-identically distributed client data.
* Implementing decentralized preprocessing.
* Evaluating the models on independent datasets.

13. Disclaimer

FedCognitAI is developed for academic research and educational purposes only.

The project is not a clinically validated diagnostic system. Its predictions must not be used as a substitute for professional medical assessment or diagnosis.

⸻
## Problem Statement

The project aims to predict the next-visit cognitive diagnosis
(CN, MCI, or AD) using longitudinal ADNI data.

It compares centralized machine learning with federated
learning using the FedAvg algorithm.

## Target Users

- Artificial Intelligence students
- Machine Learning researchers
- Students interested in Federated Learning
- Academic project evaluators

This application is not intended for clinical use.

## Technologies and Their Roles

- Python: Main programming language.
- Pandas: Data loading and manipulation.
- NumPy: Numerical computations.
- Scikit-learn: Preprocessing, model training and evaluation.
- Joblib: Saving and loading trained models.
- Streamlit: Interactive application interface.
- Altair: Performance visualization.

## How to Use the Application

1. Install the required dependencies:

   pip install -r requirements.txt

2. Run the application:

   streamlit run app.py

3. Open the Prediction tab.
4. Enter the required patient features.
5. Click Predict Next Diagnosis.
6. Compare centralized and federated predictions.
7. Open Model Comparison to view performance metrics.
8. Open About Project to review project information.

## Expected Output

The application provides:

- Predicted diagnosis labels.
- Class probability estimates.
- Centralized and federated prediction comparison.
- Model performance metrics.
- Interactive performance charts.

## Ethical Considerations

This project is developed for educational and academic
research purposes only. Predictions must not be used
for clinical diagnosis or medical decisions.

FedCognitAI | Academic Artificial Intelligence Project