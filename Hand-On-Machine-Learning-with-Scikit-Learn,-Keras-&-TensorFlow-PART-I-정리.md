# I. The Fundamentals of Machine Learning
## 1. The Machine Learning Landscape
### What Is Machine Learning?
* Data에서부터 학습하도록 computer를 programming하는 과학(또는 예술)
* "어떤 작업T에 대해 computer의 성능을 P로 측정했을 때 경험 E로 인해 성능이 향상됐다면, 이 computer program은 작업 T와 성능 P에 대한 경험 E로 학습한 것이다" (Tom Michell, 1997)
### Why Use Machine Learning?
* 
### Examples of Applications
### Types of Machine Learning Systems
#### Supervised/Unsupervised Learning
#### Batch and Online Learning
#### Instance-Based Versus Model-Based Learning
### Main Challenges of Machine Learning
#### Insufficient Quantity of Training Data
#### Nonrepresentative Training Data
#### Poor-Quality Data
#### Irrelevant Features
#### Overfitting the Training Data
#### Underfitting the Training Data
#### Stepping Back
### Testing and Validating
#### Hyperparameter Tuning and Model Selection
#### Data Mismatch
### Exercises
## 2. End-to-End Machine Learning Project
1. 큰 그리 보기
2. Data 구하기
3. Data로부터 통찰을 얻기 위해 탐색하고 시각화
4. Machine Learning algorithm을 위해 data 준비
5. Model 선택, 훈련
6. Model 상세 조정
7. Solution 제시
8. System launching, monitoring, 유지보수
### Working with Real Data
### Look at the Big Picture
#### Frame the Problem
* Business의 목적이 정확히 무언인가?
* 현재 Solution은 어떻게 구성되어 있나?
#### Select a Performance Measure
#### Check the Assumptions
### Get the Data
#### Create the Workspace
#### Download the Data
#### Take a Quick Look at the Data Structure
#### Create a Test Set
### Discover and Visualize the Data to Gain Insights
#### Visualizing Geographical Data
#### Looking for Correlations
#### Experimenting with Attribute Combinations
### Prepare the Data for Machine Learning Algorithms
#### Data Cleaning
#### Handling Text and Categorical Attributes
#### Custom Transformers
#### Feature Scaling
#### Transformation Pipelines
### Select and Train a Model
#### Training and Evaluating on the Training Set
#### Better Evaluation Using Cross-Validation
### Fine-Tune Your Model
#### Grid Search
#### Randomized Search
#### Ensemble Methods
#### Analyze the Best Models and Their Errors
#### Evaluate Your System on the Test Set
### Launch, Monitor, and Maintain Your System
### Try It Out!
### Exercises
## 3. Classification
### MNIST
### Training a Binary Classifier
### Performance Measures
#### Measuring Accuracy Using Cross-Validation
#### Confusion Matrix
#### Precision and Recall
#### Precision/Recall Trade-off
#### The ROC Curve
### Multiclass Classification
### Error Analysis
### Multilabel Classification
### Multioutput Classification
### Exercises
## 4. Training Models
### Linear Regression
#### The Normal Equation
#### Computational Complexity
### Gradient Descent
#### Batch Gradient Descent
#### Stochastic Gradient Descent
#### Mini-batch Gradient Descent
### Polynomial Regression
### Learning Curves
### Regularized Linear Models
#### Ridge Regression
#### Lasso Regression
#### Elastic Net
#### Early Stopping
### Logistic Regression
* Logistic regressio(or Logit regression)은 sample이 특정 class에 속할 확률 추정시 널리 사용. 
* 추정 확률이 50%를 넘으면 label이 1인 양성class(positive class), 그렇지 않으면 0인 음성class(negative class)를 예측하는 이진 분류기
#### Estimating Probabilities
* logistic regression model은 입력 특성의 가중치 합을 계산함. 대신 선형 회귀처럼 바로 결과를 출력하지 않고 결과 값의 logistic을 출력
* logistic은 0과 1사이의 값을 출력하는 sigmoid 함수임
* Logit: logit(p) = log(p / (1-p))로 정의되는 logit함수가 logistic함수(sigmoid)함수의 역함수라는 사실에서 이름을 따옴. logit은 양성 class의 추정 확률과 음성 class 추정확률 사이의 log 비율이므로 log-odds라고도 함. 
#### Training and Cost Function
* 훈련의 목적은 양성 sample에 대해서는 높은 확률을 추정하고, 음성 sample에 대해서는 낮은 확률을 추정하는 parameter vector θ를 찾는 것
#### Decision Boundaries

#### Softmax Regression
* logistic 회귀 model은 여러 개의 이진 분류기를 훈련시켜 연결하지 않고 multi class를 지원하돌고 일반화 될 수  있음.이를 softmax regression, multinomial logistic regression라고 함
* sample x -> 각 class k에 대한 점수 s<sub>k</sub>(x)를 계산 -> 계산된 점수에 softmax 함수 적용 -> 각 class의 확률 추정
* softmax회귀 분류기는 한번에 하나의 class만 예측. 즉 multi class임(multi output이 아님)
* 훈련방법: model이 target class에 대해서 높은 확률을(그리고 다른 class에 대해서는 낮은 확률을) 추정하도록 만드는 것이 목적. cross entropy 비용함수 사용. cross entropy는 추정된 class의 확률이 target class에 얼마나 잘 맞는지 측정하는 용도로 종종 사용
* sklearn의 LogisticRegression 사용
  ** class가 둘 이상일때는 OvA 전략을 사용하지만, multi_class='mutinomial'로 바꾸면 softmax 회귀를 사용할 수 있음. solver='lbfgs'와 같이 softmax 회귀를 지원하는 algorithm을 지정
### Exercises
## 5. Support Vector Machines
* SVM(Support Vector Machine)은 매우 강력하고 선형이나 비선형 분류, 회귀, 이상치 탐색에도 사용하는 다목적 machine learning model, 특히 복잡한 분류 문제에 잘 들어 맞으며 작거나 중간 크기의 dataset에 적합
### Linear SVM Classification
* Large Margin classification: SVM 분류기를 class사이에 가장 폭이 넓은 도로를 찾는 것을 생각할 수 있음
* Support Vector: 도로 바깥 쪽에 훈련 sample을 추가해도 결정 경계에 전혀 영향이 없고, 도로 경계에 위치한 sample에 의해 전적을 결정되는 sample
* SVM은 특성의 scale에 민감. sklearn의 StandardScaler를 사용하면 결정 경계가 후러신 좋아짐
#### Soft Margin Classification
* Hard Margin Classification: 모든 sample이 도로 바깥쪽으로 올바르게 분류됨. data가 선형적으로 구분될 수 있어야 제대로 동작하며, 이상치에 민감한 두가지 문제가 있음
* Sort Margin Classification: Hard margin classification 문제를 피하기 위해 유연한 model이 필요하며, 도록 폭을 가능한 넓게 유지하는 것과 margin violation사이의 적정한 균형을 잡는 방법. margin viloation는 나쁘므로 일반적으로 낮은 것이 좋음
* sklearn의 SVM model사용시 hyperparameter C를 사용하여 도록 폭을 조절. SVM model이 과적합이라면 C를 줄여 감소시킬 수 있음
### Nonlinear SVM Classification
#### Polynomial Kernel
#### Similarity Features
#### Gaussian RBF Kernel
#### Computational Complexity
### SVM Regression
### Under the Hood
#### Decision Function and Predictions
#### Training Objective
#### Quadratic Programming
#### The Dual Problem
#### Kernelized SVMs
#### Online SVMs
### Exercises
## 6. Decision Trees
### Training and Visualizing a Decision Tree
### Making Predictions
### Estimating Class Probabilities
### The CART Training Algorithm
### Computational Complexity
### Gini Impurity or Entropy?
### Regularization Hyperparameters
### Regression
### Instability
### Exercises
## 7. Ensemble Learning and Random Forests
### Voting Classifiers
### Bagging and Pasting
#### Bagging and Pasting in Scikit-Learn
#### Out-of-Bag Evaluation
### Random Patches and Random Subspaces
### Random Forests
#### Extra-Trees
#### Feature Importance
### Boosting
#### AdaBoost
#### Gradient Boosting
### Stacking
### Exercises
## 8. Dimensionality Reduction
### The Curse of Dimensionality
### Main Approaches for Dimensionality Reduction
#### Projection
#### Manifold Learning
### PCA
#### Preserving the Variance
#### Principal Components
#### Projecting Down to d Dimensions
#### Using Scikit-Learn
#### Explained Variance Ratio
#### Choosing the Right Number of Dimensions
#### PCA for Compression
#### Randomized PCA
#### Incremental PCA
### Kernel PCA
#### Selecting a Kernel and Tuning Hyperparameters
### LLE
### Other Dimensionality Reduction Techniques
### Exercises
## 9. Unsupervised Learning Techniques
### Clustering
#### K-Means
#### Limits of K-Means
#### Using Clustering for Image Segmentation
#### Using Clustering for Preprocessing
#### Using Clustering for Semi-Supervised Learning
#### DBSCAN
#### Other Clustering Algorithms
### Gaussian Mixtures
#### Anomaly Detection Using Gaussian Mixtures
#### Selecting the Number of Clusters
#### Bayesian Gaussian Mixture Models
#### Other Algorithms for Anomaly and Novelty Detection
### Exercises