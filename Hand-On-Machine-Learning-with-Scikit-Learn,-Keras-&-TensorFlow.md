# II. Neural Networks and Deep Learning
## 10. Introduction to Artificial Neural Networks with Keras
* 인공 신경망은 뇌에 있는 생물학적 neuron network에서 영감을 받은 machine learning model
* 인공 신경망은 deep learning의 핵심
* Keras는 신경망의 구축, 훈련, 평가, 실행을 목적으로 설계된 멋지고 간결한 고수준 API
### From Biological to Artificial Neurons
* 인공신경망의 부흥
  * 신경망을 훈련하기 위한 data가 엄청나게 많아졌음
  * H/W가 크게 발정함
  * 훈련 algorithm 향상
  * 일부 인공 신경망의 이론상 제한이 실전에서 문제가 되지 않음이 밝혀짐
  * 인공 신경망이 투자와 진보의 선순환에 들어간 것으로 보임
#### Biological Neurons
#### Logical Computations with Neurons
* 매컬러와 피츠가 생물학적 neuron에서 착안한 매우 단순한 model 제안했으며 이는 향후 artificial neuron이 됨
* 이 model은 하나 이상의 이진(on/off) 입력과 이진 출력 하나를 가짐
#### The Perceptron
* 가장 간단한 인공 신경망 구조 중 하나로 1975년 프랑크 로젠블라트(Frank Rosenblatt)가 제안
* Perceptron은 TLU(threshold logit unit), LTU(linear threadhold unit)으로 불리는 조금 다른 형태의 인공 neuron을 기반으로 함
* 입력과 출력이 (이진 on/off 값이 아닌) 어떤 숫자이고, 각각의 입력 연결은 가중치와 연관됨
* **TLU는 입력 가중치 합을 계산(z=w<sub>1</sub>x<sub>1</sub>+w<sub>2</sub>x<sub>2</sub>+...+w<sub>n</sub>x<sub>n</sub>=X<sup>T</sup>W) 뒤 계산된 합에 **계단함수**(step function)를 적용하여 결과 출력, 즉 h<sub>w</sub>(X)=step(z) 여기서 z=X<sup>T</sup>W**
* Perceptron에서 가장 널리 사용되는 계단 함수는 **Heaviside step function**, 이따금 부호 함수(sign function)을 대신 사용하기 함
* Perceptron은 층이 하나뿐인 TLU로 구성
* 한층에 있는 모든 neuron이 이전층의 모든 neuron과 연결되어 있을 때 이를 **완전 연결 층(fully connected layer)** 또는 **밀집 층(dense layer)** 이라 부름
* Perceptron의 입력은 **입력 neuron** 이라 불리는 특별한 통과 neuron에 주입되며 이 neuron은 어떤 입력이 주입되든 그냥 출력으로 통과시킴
* **입력층(input layer)** 은 모두 입력 neuron으로 구성
* **헤브의 규칙(Hebb's rule)** 또는 **헤브 학습(Hebbian learning)**: Donald Heb는 "The Organization of Behavior"(Wiley, 1949)에서 생물학적 neuron이 다른 neuron을 활성화시킬 때 이 두 neuron의 연결이 더 강해진다 제안함, "서로 활성화되는 세포가 서로 연결된다". 즉, 두 neuron이 동시에 활성화 될 때마다 이들 사이의 연결 가중치가 증가하는 경향이 있음
* Perceptron 학습 규칙은 오차가 감소되도록 연결을 강화시키는 것. Perceptron에 한 번에 한 개의 sample이 주입되면 각 sample에 대해 예측이 만들어짐. 잘못된 예측을 하는 모든 출력 neuron에 대해 올바른 예측을 만들 수 있도록 입력에 연결된 가중치를 강화시킴
* **Perceptron 수렴 이론(Perceptron convergence theorem)**: 훈련 sample이 선형적으로 구분될 수 있다면 이 algorithm이 정답에 수렴할 수 있음
* Perceptron은 class 확률을 제공하지 않으며 고정된 임계값을 기준으로 예측을 만듦, 이런 이유로 Perceptron보다는 logistic regression이 선호됨
* Perceptron은 XOR 문제를 풀 수 없음 => Perceptron을 여러 개 쌓아올린 **다층 Perceptron(MLP)** 으로 해결 
#### The Multilayer Perceptron and Backpropagation
* 
#### Regression MLPs
#### Classification MLPs
* Implementing MLPs with Keras
  * Installing TensorFlow 2
  * Building an Image Classifier Using the Sequential API
  * Building a Regression MLP Using the Sequential API
  * Building Complex Models Using the Functional API
  * Using the Subclassing API to Build Dynamic Models
  * Saving and Restoring a Model
  * Using Callbacks
  * Using TensorBoard for Visualization
* Fine-Tuning Neural Network Hyperparameters
  * Number of Hidden Layers
  * Number of Neurons per Hidden Layer
  * Learning Rate, Batch Size, and Other Hyperparameters
* Exercises
## 11. Training Deep Neural Networks
  * The Vanishing/Exploding Gradients Problems
    * Glorot and He Initialization
    * Nonsaturating Activation Functions
    * Batch Normalization
    * Gradient Clipping
  * Reusing Pretrained Layers
    * Transfer Learning with Keras
    * Unsupervised Pretraining
    * Pretraining on an Auxiliary Task
  * Faster Optimizers
    * Momentum Optimization
    * Nesterov Accelerated Gradient
    * AdaGrad 
    * RMSProp
    * Adam and Nadam Optimization
    * Learning Rate Scheduling
  * Avoiding Overfitting Through Regularization
    * ℓ1 and ℓ2 Regularization
    * Dropout
    * Monte Carlo (MC) Dropout
    * Max-Norm Regularization
  * Summary and Practical Guidelines
  * Exercises
## 12. Custom Models and Training with TensorFlow
  * A Quick Tour of TensorFlow
  * Using TensorFlow like NumPy
    * Tensors and Operations
    * Tensors and NumPy
    * Type Conversions
    * Variables
    * Other Data Structures
  * Customizing Models and Training Algorithms
    * Custom Loss Functions
    * Saving and Loading Models That Contain Custom Components
    * Custom Activation Functions, Initializers, Regularizers, and Constraints
    * Custom Metrics
    * Custom Layers
    * Custom Models
    * Losses and Metrics Based on Model Internals
    * Computing Gradients Using Autodiff
    * Custom Training Loops
  * TensorFlow Functions and Graphs
    * AutoGraph and Tracing
    * TF Function Rules
  * Exercises
## 13. Loading and Preprocessing Data with TensorFlow
  * The Data API
    * Chaining Transformations
    * Shuffling the Data
    * Preprocessing the Data
    * Putting Everything Together
    * Prefetching
    * Using the Dataset with tf.keras
  * The TFRecord Format
    * Compressed TFRecord Files
    * A Brief Introduction to Protocol Buffers
    * TensorFlow Protobufs
    * Loading and Parsing Examples
    * Handling Lists of Lists Using the SequenceExample Protobuf
  * Preprocessing the Input Features
    * Encoding Categorical Features Using One-Hot Vectors
    * Encoding Categorical Features Using Embeddings
    * Keras Preprocessing Layers
  * TF Transform
  * The TensorFlow Datasets (TFDS) Project
  * Exercises
## 14. Deep Computer Vision Using Convolutional Neural Networks
  * The Architecture of the Visual Cortex
  * Convolutional Layers
    * Filters
    * Stacking Multiple Feature Maps
    * TensorFlow Implementation
    * Memory Requirements
  * Pooling Layers
    * TensorFlow Implementation
  * CNN Architectures
    * LeNet-5
    * AlexNet
    * GoogLeNet
    * VGGNet
    * ResNet
    * Xception
    * SENet
  * Implementing a ResNet-34 CNN Using Keras
  * Using Pretrained Models from Keras
  * Pretrained Models for Transfer Learning
  * Classification and Localization
  * Object Detection
    * Fully Convolutional Networks
    * You Only Look Once (YOLO)
  * Semantic Segmentation
  * Exercises
## 15. Processing Sequences Using RNNs and CNNs
  * Recurrent Neurons and Layers
    * Memory Cells
    * Input and Output Sequences
  * Training RNNs
  * Forecasting a Time Series
    * Baseline Metrics
    * Implementing a Simple RNN
    * Deep RNNs
    * Forecasting Several Time Steps Ahead
  * Handling Long Sequences
    * Fighting the Unstable Gradients Problem
    * Tackling the Short-Term Memory Problem
  * Exercises
## 16. Natural Language Processing with RNNs and Attention
  * Generating Shakespearean Text Using a Character RNN
    * Creating the Training Dataset
    * How to Split a Sequential Dataset
    * Chopping the Sequential Dataset into Multiple Windows
    * Building and Training the Char-RNN Model
    * Using the Char-RNN Model
    * Generating Fake Shakespearean Text
    * Stateful RNN
  * Sentiment Analysis
    * Masking
    * Reusing Pretrained Embeddings
  * An Encoder–Decoder Network for Neural Machine Translation
    * Bidirectional RNNs
    * Beam Search
  * Attention Mechanisms
    * Visual Attention
    * Attention Is All You Need: The Transformer Architecture
* Recent Innovations in Language Models
* Exercises
## 17. Representation Learning and Generative Learning Using Autoencoders and GANs
  * Efficient Data Representations
  * Performing PCA with an Undercomplete Linear Autoencoder
  * Stacked Autoencoders
    * Implementing a Stacked Autoencoder Using Keras
    * Visualizing the Reconstructions
    * Visualizing the Fashion MNIST Dataset
    * Unsupervised Pretraining Using Stacked Autoencoders
    * Tying Weights
    * Training One Autoencoder at a Time
  * Convolutional Autoencoders
  * Recurrent Autoencoders
  * Denoising Autoencoders
  * Sparse Autoencoders
  * Variational Autoencoders
    * Generating Fashion MNIST Images
  * Generative Adversarial Networks
    * The Difficulties of Training GANs
    * Deep Convolutional GANs
    * Progressive Growing of GANs
    * StyleGANs
  * Exercises
## 18. Reinforcement Learning
  * Learning to Optimize Rewards
  * Policy Search
  * Introduction to OpenAI Gym
  * Neural Network Policies
  * Evaluating Actions: The Credit Assignment Problem
  * Policy Gradients
  * Markov Decision Processes
  * Temporal Difference Learning
  * Q-Learning
    * Exploration Policies
    * Approximate Q-Learning and Deep Q-Learning
  * Implementing Deep Q-Learning
  * Deep Q-Learning Variants
    * Fixed Q-Value Targets
    * Double DQN
    * Prioritized Experience Replay
    * Dueling DQN
  * The TF-Agents Library
    * Installing TF-Agents
    * TF-Agents Environments
    * Environment Specifications
    * Environment Wrappers and Atari Preprocessing
    * Training Architecture
    * Creating the Deep Q-Network
    * Creating the DQN Agent
    * Creating the Replay Buffer and the Corresponding Observer
    * Creating Training Metrics
    * Creating the Collect Driver
    * Creating the Dataset
    * Creating the Training Loop
  * Overview of Some Popular RL Algorithms
  * Exercises
## 19. Training and Deploying TensorFlow Models at Scale
  * Serving a TensorFlow Model
    * Using TensorFlow Serving
    * Creating a Prediction Service on GCP AI Platform
    * Using the Prediction Service
  * Deploying a Model to a Mobile or Embedded Device
  * Using GPUs to Speed Up Computations
    * Getting Your Own GPU
    * Using a GPU-Equipped Virtual Machine
    * Colaboratory
    * Managing the GPU RAM
    * Placing Operations and Variables on Devices
    * Parallel Execution Across Multiple Devices
  * Training Models Across Multiple Devices
    * Model Parallelism
    * Data Parallelism
    * Training at Scale Using the Distribution Strategies API
    * Training a Model on a TensorFlow Cluster
    * Running Large Training Jobs on Google Cloud AI Platform
    * Black Box Hyperparameter Tuning on AI Platform
  * Exercises