Random forests with Greedy Recursive Splitting, [Infogain](https://www.geeksforgeeks.org/machine-learning/information-gain-and-mutual-information-for-machine-learning/) Objective, and mode-based voting ensemble method <br>
Bootstrapping is used (sampling with replacement), but full feature set is used instead of a subset, becuase feature set is already small.<br>
Dataset: Repurposed [KNN](https://www.kaggle.com/datasets/gkalpolukcu/knn-algorithm-dataset) <br>
Accuracy: Average 95% with 1000 random decision trees with depth 100 and bins (discretization of continuous features) 100. 
30 features, (32 columns, 1 id column, 1 binary output label column, 30 learnable features). <br>
Makefile quick guide: Make read to compile read file, make run to run prediction, make debug to debug 
