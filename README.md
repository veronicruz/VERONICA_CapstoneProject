# BINF5507-Capstoneproject
Exploration and Comparison of DTW-KNN Classification 
The project involves deployment of a DTW-KNN, a time series classification algorthim which utilizies KNN classification with DTW as a distance metric. Further, the model will be compared and evaluated against other classification algorthims (standard KNN with euclidean distance and SVM). Perfomance on classifying TwoLeadECG data, obtained from UCR Time Series Classification Archive, will be evaluated with accuracy, F1-Score, confusion matrix, and classification report. For more visualizations of their performance, AUROC curve will be generate. Investigation of DTW-KNN optimal parameters will also be conducted and visualized to illustrate DTWs impact on KNN classification.


Files
Data: Contains TwoLeadECG datasets - test and train.
load_data.py: Contains function to open and read ECG data.
plotting.py: Contains all plotting functions to generating visualizations (i.e. AUROC etc.).
main.ipynb: Jupyter notebook demonstrate DTW-KNN time series classifcation and compare against euclidean KNN & SVM.
README.md: Project documentation.

Dataset - TwoLeadECG_TEST.txt, TwoLeadECG_TRAIN.txt
Description: The dataset was dervived from one ECG record from MIT-BIH Long-Term ECG Database, covering a time interval between 420 - 1019 seconds. The data was preprocessed and z-normalized prior by the UCR Archive authors. The dataset is split into two: test data and train data. There are two labeled classes: class 0 and class 1.

Features 
- Test set: 1139 samples 
- Train set: 23 samples
- Each sample is a univariate timeseries made of 82 time points.

Functions

load_data.py 
1. load_two_lead_ecg_data(file_path, folder_name = 'data') 
    Purpose: Loads the TwoLeadECG test and train data set from data file for use.
    Parameters: 
    - file_path (str): The name of the file to load
    - folder_name (str): The name of the folder containing the file. Default is 'data'.    
    
    Return: 
    - targets (pandas.Series): Class labels for each time series, relabeled from (1, 2) to (0, 1).
    - signals (pandas.DataFrame): Time series data, with each row representing one sample (82 time points).

plotting.py 
1. plot_figure(modelScores, nn=1)
    Purpose: Plots ROC curves from a dictionary of model scores, including false positive rate (FPR), true positive rate (TPR), and AUC.

    Parameters: 
    - modelScores: Evaluation scores of models trained for comparsion (DTW-KNN, KNN, SVM) 
    - nn(int): Number of neighbors used (k value). Default is 1.
    

2. plot_aurocs(y_test, x_test, models, nn=1)
    Purpose: Generates AUROC (Area Under the Receiver Operating Characteristic) curves for each classifier to visualize and compare model performance.
    Parameters: 
    - x_test: Input test times series data
    - y_test: Ttrue class labels. 
    - models(dict): Dictionary of trained models (DTW-KNN, KNN, SVM)
    - nn(int): Number of neighbors used (k value). Default is 1.

3. plot_window(x_train, y_train, x_test, y_test, nn = 1)
    Purpose: Remove redundant or duplicate columns based on correlation threshold (correlation > threshold).
    Parameters: 
    - x_train, y_train: Train time series and labels.
    - x_test, y_test: Test time series and labels. 
    - nn(int): Number of neighbors used (k value). Default is 1.    

How to Run
1. Clone the repository
2. Ensure you have Python 3.x and dependencies installed - see below.
3. Run load_data.py and plotting.py
3. Run main.ipynb notebook and run each cell in order its presented
4. Explore the outputs

Output
- Loaded datasets for training and testing ready to implement into DTW-KNN, KNN, & SVM models.
- Trained and fit DTW-KNN, KNN, and SVM classification models with basic parameter tuning 
- Evaluated model predictions with evaluation metrics (accuracy, F1, AUROC, confusion matrix & classification report).
- Visualizations: AUROC curve and DTW constraint plot (Sakoe-Chiba radius vs accuracy)

Dependencies
- pandas
- numpy
- scikit-learn
- matplotlib
- tslearn