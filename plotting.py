#=============================================================================================#
#                              IMPORT LIBRARIES FOR PLOTTING                                  #
#=============================================================================================#
import matplotlib.pyplot as plt, pandas as pd
from sklearn.metrics import roc_curve, auc 
from tslearn.neighbors import KNeighborsTimeSeriesClassifier 

#=============================================================================================#
#                                     PLOTTING  FUNCTIONS                                     #
#=============================================================================================#

def plot_figure(modelScores, nn=1):
    """
    This function creates a ROC-Curve plot to compare the scores of DTW-KNN to SVM and KNN.

    Parameters: 
    - modelScores: Evaluation scores of models trained for comparsion (DTW-KNN, KNN, SVM) 
    - nn: k score set to 1 as standard for ECG data classification 
    """
     #---- Plot Aesthetics ----       
    model_colours = {
        "DTW-KNN": "#6dbde5",  
        "KNN": "#ffae2d",      
        "SVM": "#ffe312"       
        }
    
    plt.figure(figsize=(8, 6))
    for name, scores in modelScores.items():
        plt.plot(scores['fpr'],
                 scores['tpr'],
                 label=f"{name} (AUC = {scores['roc_auc']:.3f})",
                 color=model_colours.get(name))
    
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random chance')  # Random chance line
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"AUROC Comparison: DTW-KNN vs k-NN & SVM", fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=':', color='lightgray')
    plt.tight_layout()
    plt.show()
    plt.close()

def plot_aurocs(y_test, x_test, models, nn = 1):
    """
    This function creates a AUROC-Curve plot to compare the scores of DTW-KNN to SVM and KNN.

    Parameters: 
    - x_test: Test data inputs to evaluate performance 
    - y_test: Test data targets to evaluate performance 
    - models: DTW-KNN, KNN, SVM models trained for comparison 
    - nn: k score set to 1 as standard for ECG data classification  

    """
    # Convert y_test to one-hot encoding and flatten
    y_test_bin = pd.get_dummies(y_test).to_numpy().ravel()

    modelScores = {}
    for name, model in models.items():
        # Predict n-class probabilities
        try:
            y_score = model.predict_proba(x_test)
        except AttributeError: # KNeighborsTimeSeriesClassifier needs input to be converted to numpy
            y_score = model.predict_proba(x_test.to_numpy())
        # Compute ROC AUC score
        fpr, tpr, _ = roc_curve(y_test_bin, y_score.ravel())
        modelScores[name] = {"fpr": fpr, "tpr": tpr, "roc_auc": auc(fpr, tpr)}

    plot_figure(modelScores, nn)

def plot_window(x_train, y_train, x_test, y_test, nn = 1):
    """
    This function plots accuracy against the percent dynamic time warping allowed. 

    Parameters: 
    - x_train: Train data inputs to train model on ECG data
    - y_train: Train data targets to train model on ECG data
    - x_test: Test data inputs to evaluate performance 
    - y_test: Test data targets to evaluate performance 
    - nn: k score set to 1 as standard for ECG data classification  

    """
    radii = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    accuracies = []
    for r in radii:
        radius = int(len(x_train[0]) * r / 100)
        model = KNeighborsTimeSeriesClassifier(
            n_neighbors=nn,
            metric="dtw",
            metric_params={"sakoe_chiba_radius": radius}
        )
        model.fit(x_train, y_train)
        acc = model.score(x_test, y_test)
        accuracies.append(acc)

    plt.plot(radii, accuracies, marker='o', color="#4bc3d1")
    plt.xlabel("Sakoe-Chiba Radius (% Signal Length)")
    plt.ylabel("Accuracy")
    plt.title(f"DTW-KNN Performance Accuracy Against Constraint Metric", fontweight='bold')
    plt.grid(True, linestyle=':', color='lightgray')
    plt.show()