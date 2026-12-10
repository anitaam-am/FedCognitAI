FedCognitAI

Federated Learning for Cognitive Diagnosis Prediction

1. Project Overview

FedCognitAI is an educational machine learning project that predicts the cognitive diagnosis at a participant’s next visit using longitudinal data from the Alzheimer’s Disease Neuroimaging Initiative (ADNI).

The project implements and compares two machine learning approaches:

* Centralized Machine Learning
* Federated Learning using the FedAvg algorithm

2. Dataset

The project uses longitudinal ADNI data.

The prediction task involves three diagnosis classes:

* CN: Cognitively Normal
* MCI: Mild Cognitive Impairment
* AD: Alzheimer’s Disease

Selected features include:

* Age
* Years of Education
* MMSE Score
* Gender
* Current Diagnosis

3. Project Architecture

Centralized Model

* Algorithm: SGDClassifier
* Preprocessing: Imputation, Standardization, and One-Hot Encoding

Federated Model

* Algorithm: SGDClassifier
* Aggregation: FedAvg
* Number of Clients: 3
* Communication Rounds: 20
* Local Epochs: 1

Three clients are simulated by dividing participants into separate groups.

4. Data Processing

The project includes:

* Data inspection and quality assessment
* Participant demographic integration
* Data cleaning and preprocessing
* Feature preparation
* Participant-level train/test splitting
* Federated client assignment

Participant-level separation is used to prevent participant leakage between training and testing datasets.

5. Model Evaluation

Both models are evaluated using:

* Accuracy
* Macro Precision
* Macro Recall
* Macro F1-score
* Confusion Matrix
* Classification Report

6. Experimental Results

Metric	Centralized	Federated
Accuracy	0.9162	0.9162
Macro Precision	0.9286	0.9286
Macro Recall	0.8963	0.8963
Macro F1-score	0.9091	0.9091

Both models achieved identical predictions on the test dataset, as reported by the project.

7. Interactive Application

The project includes an interactive Streamlit application with three main sections:

* Prediction
* Model Comparison
* About Project

8. Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Altair
* Joblib

9. Installation and Execution

Install the required dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

10. Limitations

* Federated clients are simulated locally.
* Data preprocessing is currently performed centrally.
* The project does not represent deployment across independent hospitals.
* Model predictions are not intended for clinical diagnosis.

11. Disclaimer

This project is developed for academic research and educational purposes only. Its predictions must not be used as a substitute for professional medical diagnosis.