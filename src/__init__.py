"""Runtime prediction and scheduling simulation for choosing a runtime predictor in GPU clusters.

study               : workloads, predictors and policies of the study
scores              : the nine metrics, alignment and selection loss
statistics          : bootstrap over the confirmation workloads
data_loading        : loads the Alibaba job sample
feature_engineering : temporal, categorical and cluster load features
tuning              : hyperparameter search and final training
training            : trains the 18 predictors with the chosen hyperparameters
models              : neural network architectures and regression metrics
simulation          : event-driven cluster simulators
"""
