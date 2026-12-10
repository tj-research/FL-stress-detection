Software: Anaconda >> Jupyter notebook
Dependencies: Run %pip install tensorflow 
Directories and Files
1. FedAvg_WESAD_Baseline+Defense is the subject-independent cross-validation experiment file.
2. Inference_Attacks contains the attacks (Reported MIA)
3. FedAvg_WESAD_subject_depend is the  subject-dependent experiment file
4. results is a directory/folder that will contain experimental results for FedAvg_WESAD_Baseline+Defense and Inference_Attacks
5. When running the Inference_Attacks file, it will automatically create another directory in the results directory to save attack results.

Experiment Configuration:
Add directory to the dataset (FedAvg_WESAD_Baseline+Defense) on Line 36

# Privacy experiment switch.
Baseline: >> FedAvg_WESAD_Baseline+Defense >> Line 95 >> PRIVACY_MODE = "none" 	# "none" for Baseline, "clip" for CLIP_NORM, or "clip_dp" for NOISE_MULTIPLIER
Baseline: >> FedAvg_WESAD_Baseline+Defense >> Line 96 >> CLIP_NORM = 0.0 	#0.5 if PRIVACY_MODE = "clip"
Baseline: >> FedAvg_WESAD_Baseline+Defense >> Line 97 >> NOISE_MULTIPLIER = 0.0 # 0.01, 0.12 if PRIVACY_MODE = "clip_dp"

# Model experiment switch.
Baseline: >> FedAvg_WESAD_Baseline+Defense >> Line 105 >> MODEL_VARIANT = "temporal_attention"  # temporal_attention = CNN + BiLSTM + Attention | temporal_no_attention = CNN + BiLSTM  | pooled_cnn_dense  = CNN only.

# Sampling-rate experiment switch.
Baseline: >> FedAvg_WESAD_Baseline+Defense >> Line 106 >> COMMON_RATE_ABLATION = True  # True: target rates; False: original rates |  True  -> target rates: BVP=16, ACC=16, EDA=4, TEMP=4 Hz. | False -> original WESAD rates: BVP=64, ACC=32, EDA=4, TEMP=4 Hz.

NOTE:
Changing the file or directory name will require updating Inference_Attacks file on line 50 to match the new directory or file name.
How to run the experiment for Baseline:
Open the Python file (FedAvg_WESAD_Baseline+Defense.py), select all, and copy the code.

In Jupyter Notebook:
A browser window should open automatically; click New >> Python 3 (the exact name may be something like Python 3 (ipykernel)).
A new notebook will open.
Paste the code you copied from this file (FedAvg_WESAD_Baseline+Defense). 
NOTE: Make sure both FedAvg_WESAD_Baseline+Defense and your new file (Untitled.ipynb) are in the same directory.
