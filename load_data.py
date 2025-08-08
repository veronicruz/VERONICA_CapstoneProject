import pandas as pd

def load_two_lead_ecg_data(file_path, folder_name = 'data'):
    """
    Purpose: This function is used to load the ECG datasets. 
     
     Parameters: 
        - file_path (str): The name of the file to load
        - folder_name (str): The name of the folder containing the file   
    
    Return: 
        - targets: Class labels for each time series, relabeled from (1, 2) to (0, 1).
        - signals: Time series data, with each row representing one sample (82 time points).
    """ 
    with open(f"{folder_name}/{file_path}", 'r') as file:
        data = file.readlines()
    
    targets, signals = [], []
    for line in data:
        out_list = line.strip().split(',')
        out_list[-1].strip('\n')
        targets.append(int(out_list[0]))
        signals.append([float(x) for x in out_list[1:]])
    
    targets = pd.Series(targets).subtract(1) #Relabeling class to fit order (0,1)
    signals = pd.DataFrame(signals)

    return targets, signals 

