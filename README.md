# Lumpy Skin Disease Prediction System

## Project Overview

An end-to-end machine learning and data analytics
project for Lumpy Skin Disease classification using
environmental, geographic and livestock-related features.

The project includes data preprocessing, exploratory
data analysis, machine learning, hyperparameter tuning,
geographic validation and an interactive Streamlit dashboard.

## Dataset Information

| Description | Value |
|---|---:|
| Original Records | 24,803 |
| Cleaned Records | 23,726 |
| Input Features | 16 |
| Disease Positive | 1,962 |
| Disease Negative | 21,764 |
| Missing Values After Cleaning | 0 |
| Duplicate Records After Cleaning | 0 |

## Machine Learning Algorithms

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- Gradient Boosting
- Tuned Random Forest

## Optimized Random Forest Performance

| Metric | Geographic Holdout Result |
|---|---:|
| Accuracy | 97.52% |
| Precision | 87.61% |
| Recall | 96.78% |
| F1-Score | 91.96% |
| ROC-AUC | 99.10% |
| Average Precision | 94.04% |

## Dashboard Features

- Interactive Home Dashboard
- Data Analytics and Dataset Filters
- 24 Data Visualization Charts
- Model Performance Comparison
- Confusion Matrices
- ROC and Precision-Recall Curves
- Geographic Cross-Validation
- Feature Importance Analysis
- Single Disease Prediction
- Batch CSV Prediction
- Downloadable CSV Reports
- About Project Page

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Joblib
- Streamlit
- Jupyter Notebook
- Visual Studio Code

## Project Structure

    Lumpy_Skin_Disease_Prediction/
    ├── .streamlit/
    ├── dashboard/
    ├── data/
    ├── charts/
    ├── models/
    ├── notebooks/
    ├── reports/
    ├── .gitignore
    ├── README.md
    ├── requirements.txt
    └── test_project.py

## Installation

Install the required Python libraries:

    pip install -r requirements.txt

## Run the Application

    python -m streamlit run dashboard/app.py

## Run Project Testing

    python test_project.py

## Project Limitations

- The dataset contains imbalanced classes.
- Tuned geographic cross-validation F1-score was 57.47%.
- Geographic holdout performance may not generalize
  to new regions.
- Model scores are not calibrated disease probabilities.
- Independent external validation is required.

## Future Enhancements

- Real-time environmental data integration
- Geographic information system integration
- Mobile application development
- Model probability calibration
- Automated model monitoring

## Disclaimer

This project is developed for academic and research
purposes only. It is not a veterinary diagnostic tool.

## Live Application

The Lumpy Skin Disease Prediction System has been
successfully deployed on Streamlit Community Cloud.

Live Dashboard:
https://lumpy-skin-disease-prediction.streamlit.app

## GitHub Repository

https://github.com/buddaraju399-byte/lumpy-skin-disease-prediction

## Deployment Environment

- Local Python Version: 3.15.3
- Cloud Python Version: 3.14
- Hosting Platform: Streamlit Community Cloud
- Version Control: Git and GitHub
- Application Entry Point: dashboard/app.py

## Final Testing Results

- Local application testing: Passed
- Cloud deployment: Successful
- All six dashboard pages: Passed
- Single disease prediction: Passed
- Batch CSV prediction: Passed
- CSV and PNG downloads: Passed
- Mobile responsiveness: Passed
- Online application testing: Passed

## Project Status

Completed and successfully deployed.

All development, data preprocessing, exploratory data
analysis, machine learning, model optimization,
dashboard development and application testing
have been completed successfully.