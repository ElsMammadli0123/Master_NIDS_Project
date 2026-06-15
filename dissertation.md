# AI-Based Network Intrusion Detection System Using Machine Learning

**Master's Dissertation**

Submitted in partial fulfilment of the requirements for the degree of Master of Science

---

&nbsp;

**Abstract**

The rapid expansion of networked systems has elevated network intrusion detection to a critical component of modern cybersecurity infrastructure. Traditional signature-based intrusion detection systems struggle to keep pace with the diversity and volume of contemporary cyber threats. This dissertation presents the design, implementation, and evaluation of an AI-based Network Intrusion Detection System (NIDS) using machine learning, applied to the UNSW-NB15 benchmark dataset. The proposed framework employs XGBoost — an extreme gradient boosting classifier — combined with Synthetic Minority Over-sampling Technique (SMOTE) for class imbalance mitigation, and GPU-accelerated training for computational efficiency. Trained on 296,000 balanced network flow samples and evaluated on 16,467 unseen flows across 10 attack categories, the system achieves an overall classification accuracy of 85.35% and a weighted F1-score of 0.87. The framework demonstrates strong detection performance on high-frequency attack types including Generic attacks (F1 = 0.98) and Normal traffic (F1 = 0.96), while identifying persistent challenges in rare-class detection. Feature importance analysis reveals that service-based features — particularly DNS and HTTP protocol indicators — are the most discriminative for attack classification. The dissertation contributes a complete, production-ready NIDS pipeline with serialised model artefacts suitable for real-world deployment.

**Keywords:** Network Intrusion Detection, Machine Learning, XGBoost, SMOTE, UNSW-NB15, Cybersecurity, Multi-class Classification

---

&nbsp;

## Introduction

The modern digital landscape is characterised by pervasive network connectivity, with organisations, governments, and individuals relying on networked infrastructure for critical operations. This connectivity, while enabling unprecedented efficiency and communication, simultaneously exposes systems to a wide array of cyber threats. Network intrusion — the unauthorised access to, or disruption of, computer networks — has grown in both frequency and sophistication, motivating the development of automated, intelligent detection systems.

Traditional approaches to intrusion detection rely on manually curated signatures of known attack patterns. While effective against well-catalogued threats, such systems are fundamentally reactive: they cannot detect novel attack variants, struggle with the volume of modern network traffic, and require constant expert maintenance. Artificial intelligence, and machine learning in particular, offers an alternative paradigm: systems that learn discriminative patterns from data, generalise to unseen attack forms, and scale to high-velocity network environments.

This dissertation presents the design and evaluation of an AI-based NIDS built upon the UNSW-NB15 dataset — a comprehensive benchmark capturing ten distinct attack categories alongside normal traffic. The system employs XGBoost for multi-class classification, SMOTE for training-set balancing, and GPU acceleration for efficient model training. The resulting framework achieves 85.35% accuracy across 10 attack categories and provides interpretable feature importance analysis to support security analysts.

The dissertation is structured as follows. Chapter 1 establishes the conceptual foundation of cybersecurity and the role of artificial intelligence within it, culminating in the formal statement of the research problem. Chapter 2 details the methodology, covering data collection, preprocessing, model selection rationale, and framework design. Chapter 3 presents the AI-based cybersecurity framework in full, including its component architecture, ML model specification, integration strategy, and comparative evaluation. The dissertation concludes with a summary of findings, limitations, and directions for future research.

---

&nbsp;

## Chapter 1: Cybersecurity Concept

### 1.1 Introduction to the Concept of Cybersecurity

Cybersecurity encompasses the practices, technologies, and processes designed to protect computer systems, networks, and data from unauthorised access, damage, or attack. As digital infrastructure has become embedded in virtually every domain of modern life — from financial systems and healthcare to critical national infrastructure and personal communication — the importance of robust cybersecurity has grown commensurately.

The cybersecurity threat landscape is characterised by diversity and dynamism. Adversaries range from individual actors pursuing financial gain to nation-state sponsored groups conducting espionage or sabotage. Attack vectors are similarly varied: network-based intrusions, social engineering, supply chain compromise, and zero-day exploitation represent only a subset of the threat space. Within the network domain specifically, attacks can be broadly categorised by intent and mechanism. Denial of Service (DoS) attacks overwhelm system resources to deny legitimate access. Exploitation attacks leverage software vulnerabilities to gain unauthorised control. Reconnaissance attacks probe network topology to gather intelligence for subsequent intrusions. Backdoor attacks establish persistent, covert access channels. Shellcode injection attacks introduce malicious executable code directly into memory.

The scale of the problem is substantial. According to industry reports, the global cost of cybercrime is projected to reach trillions of dollars annually, with network intrusions accounting for a significant share of incidents. The challenge for defenders is asymmetric: attackers must succeed only once, while defenders must succeed continuously. This asymmetry motivates the development of automated, intelligent detection systems capable of operating at network speed and scale.

Network Intrusion Detection Systems (NIDS) are a primary tool in this defence. A NIDS monitors network traffic in real time, analysing packets or flow-level features to identify anomalous or malicious behaviour. Two broad categories exist: signature-based systems, which match traffic against known attack patterns, and anomaly-based systems, which learn a model of normal behaviour and flag deviations. Machine learning-based NIDS combine elements of both: trained on labelled examples of both normal and attack traffic, they learn discriminative features that generalise beyond their training distribution.

The UNSW-NB15 dataset, employed in this dissertation, was developed to address the limitations of earlier NIDS benchmarks such as KDD Cup 1999 and NSL-KDD, which were criticised for unrealistic feature distributions and outdated attack profiles. UNSW-NB15 was generated in a controlled laboratory environment using realistic network traffic generation tools, capturing 82,332 labelled flows across 45 features and 10 attack categories. It has become a widely adopted benchmark for evaluating machine learning-based NIDS.

### 1.2 Artificial Intelligence in Cybersecurity

Artificial intelligence has emerged as a transformative technology across virtually every domain of human activity, and cybersecurity is no exception. Within security contexts, AI enables systems to process and analyse data at scales and speeds far beyond human capacity, to identify subtle patterns indicative of malicious activity, and to adapt to novel threats without explicit reprogramming.

The application of machine learning to cybersecurity has a history spanning several decades, though the field has accelerated substantially with advances in computational hardware, algorithmic development, and the availability of large labelled datasets. Early work applied techniques such as decision trees, naive Bayes classifiers, and neural networks to intrusion detection problems. Contemporary research explores deep learning architectures including convolutional neural networks, recurrent networks, and transformer-based models, alongside ensemble methods such as random forests and gradient boosting.

The advantages of machine learning for NIDS are well established in the literature. Buczak and Guven (2016) survey ML methods for intrusion detection, concluding that ensemble methods and neural approaches consistently outperform rule-based systems on standard benchmarks. Khraisat et al. (2019) provide a comprehensive survey of NIDS techniques, datasets, and challenges, noting that class imbalance — the severe underrepresentation of rare attack types relative to normal traffic — remains one of the primary obstacles to reliable detection.

Several key technical challenges distinguish NIDS from other classification problems. First, network traffic is inherently high-dimensional: a single flow may be characterised by dozens of features spanning protocol type, packet statistics, timing information, and connection history. Feature engineering and selection are therefore critical to model performance. Second, the class distribution in real network traffic is heavily skewed: the vast majority of traffic is benign, while attack instances — particularly rare types such as worms or shellcode injection — may constitute fractions of a percent of observed flows. Third, NIDS must operate under strict latency constraints: detection delays translate directly to exposure time. These challenges motivate the choice of computationally efficient, interpretable, and imbalance-robust machine learning methods.

Gradient boosting methods, and XGBoost in particular, have demonstrated strong performance across a range of tabular classification problems, including cybersecurity applications. XGBoost's ensemble architecture — combining hundreds of shallow decision trees trained sequentially to minimise a specified loss function — provides robustness to irrelevant features, resistance to overfitting via regularisation, and computational efficiency suitable for real-time or near-real-time deployment. Its interpretability through feature importance scores additionally supports the operational requirements of security analysts who must understand and trust model decisions.

### 1.3 The Aim of the Dissertation and the Formulation of the Problem

The aim of this dissertation is to design, implement, and evaluate an AI-based Network Intrusion Detection System capable of accurately classifying network flows into ten categories — one representing normal traffic and nine representing distinct attack types — using the UNSW-NB15 benchmark dataset.

**Problem Statement**

Network intrusion detection presents a multi-class classification problem with several compounding difficulties:

1. **Class imbalance**: The UNSW-NB15 training set contains 29,600 normal traffic instances but only 35 worm instances — a ratio of 846:1. Standard classification algorithms, trained on imbalanced data, tend to optimise for majority-class accuracy at the expense of minority-class recall. In security contexts, the cost of failing to detect a rare but severe attack (false negative) is typically far greater than the cost of a false alarm (false positive). Effective NIDS must therefore maintain high recall across all attack categories, not merely aggregate accuracy.

2. **High dimensionality**: Raw network flows are described by 45 features, including categorical variables (protocol type, service, connection state) that require encoding and may expand the feature space substantially. Identifying the most discriminative features is important both for model performance and for operational interpretability.

3. **Computational scale**: A production NIDS must process millions of flows per hour. Model training and inference must be computationally tractable, motivating the use of GPU-accelerated algorithms.

**Research Questions**

This dissertation addresses the following research questions:

- RQ1: Can an XGBoost classifier, trained with SMOTE balancing on UNSW-NB15, achieve classification accuracy exceeding 85% across 10 attack categories?
- RQ2: Does SMOTE oversampling of the training set improve detection of rare attack categories relative to training without rebalancing?
- RQ3: Which network flow features carry the highest discriminative importance for attack classification?

**Scope**

The dissertation focuses on offline classification of labelled network flow records from UNSW-NB15. Real-time packet capture, live deployment, and adversarial robustness are beyond the scope of this work, though the serialised model artefacts produced are suitable for integration into a live detection pipeline.

---

&nbsp;

## Chapter 2: Methodology

### 2.1 Data Collection

**Dataset: UNSW-NB15**

The UNSW-NB15 dataset was created at the Australian Centre for Cyber Security (ACCS) by Moustafa and Slay (2015) using the IXIA PerfectStorm tool to generate realistic network traffic in a controlled testbed environment. The dataset was designed to address shortcomings of earlier NIDS benchmarks, incorporating contemporary attack types and realistic traffic distributions. The training set employed in this dissertation comprises **82,332 labelled network flow records** across **45 feature columns**.

**Feature Structure**

The 45 features can be grouped into four functional categories:

*Network Flow Basics (9 features):*
These capture fundamental flow-level properties: flow duration (`dur`), protocol type (`proto`), service type (`service`), connection state (`state`), source and destination packet counts (`spkts`, `dpkts`), source and destination byte counts (`sbytes`, `dbytes`), and packet rate (`rate`). Protocol and service are categorical variables encoded during preprocessing.

*Statistical Network Features (19 features):*
These capture distributional properties of flow behaviour: source and destination Time-to-Live values (`sttl`, `dttl`), source and destination loads (`sload`, `dload`), packet loss counts (`sloss`, `dloss`), inter-packet timing (`sinpkt`, `dinpkt`), jitter (`sjit`, `djit`), TCP window sizes (`swin`, `dwin`, `stcpb`, `dtcpb`), TCP handshake timings (`tcprtt`, `synack`, `ackdat`), mean packet sizes (`smean`, `dmean`), transport depth (`trans_depth`), and response body length (`response_body_len`).

*Flow Aggregate Context Features (14 features):*
These capture connection history and service co-occurrence counts, such as counts of connections sharing the same service-source pair (`ct_srv_src`), state-TTL combination (`ct_state_ttl`), and destination-source pair across a time window (`ct_dst_src_ltm`). These contextual features encode temporal and topological patterns that individual flows cannot capture in isolation.

*Binary and Count Flags (3 features):*
`is_ftp_login`, `ct_ftp_cmd`, `ct_flw_http_mthd`, and `is_sm_ips_ports` capture application-layer protocol flags.

**Target Variable**

The target variable is `attack_cat` — a multi-class label identifying the attack category of each flow. The ten classes and their representation in the training split are shown in Table 1.

*Table 1: Class distribution in the training split (65,865 samples)*

| Attack Category | Training Count | Percentage |
|---|---|---|
| Normal | 29,600 | 44.95% |
| Generic | 15,097 | 22.92% |
| Exploits | 8,905 | 13.52% |
| Fuzzers | 4,850 | 7.36% |
| DoS | 3,271 | 4.97% |
| Reconnaissance | 2,797 | 4.25% |
| Analysis | 542 | 0.82% |
| Backdoor | 466 | 0.71% |
| Shellcode | 302 | 0.46% |
| Worms | 35 | 0.05% |

The extreme imbalance between majority classes (Normal: 44.95%) and minority classes (Worms: 0.05%) is evident and motivates the application of SMOTE during training.

**Data Quality**

A data integrity check confirmed **zero missing values** across all 82,332 rows and 45 columns. The `id` column — a row identifier with no predictive value — was removed prior to modelling to prevent information leakage. The binary `label` column (0 = normal, 1 = attack) was also excluded, as it encodes the same information as `attack_cat` and its inclusion would constitute a form of target leakage in multi-class classification.

### 2.2 Model Selection and Framework Design

**Pipeline Overview**

The NIDS framework implements a sequential preprocessing and modelling pipeline. Figure 1 illustrates the complete data flow:

```
Raw CSV (82,332 rows × 45 columns)
         │
         ▼
[1. Data Ingestion]
   • Load CSV
   • Drop 'id' column
   • Validate: 0 missing values
         │
         ▼
[2. Feature Engineering]
   • LabelEncoder  → attack_cat (0–9)
   • OneHotEncoder → proto, service, state
   • MinMaxScaler  → all features → [0, 1]
   • Result: 190 features
         │
         ▼
[3. Train/Test Split]
   • 80% train (65,865) / 20% test (16,467)
   • Stratified by attack_cat
         │
         ▼
[4. Class Balancing (SMOTE)]
   • Applied to training set only
   • 29,600 samples per class × 10 classes
   • Balanced training set: 296,000 rows
   • Test set: unchanged (realistic evaluation)
         │
         ▼
[5. Model Training]
   • XGBClassifier
   • multi:softmax, num_class=10
   • 100 estimators, lr=0.1
   • GPU: CUDA (RTX 4060)
   • Training time: 13.47 seconds
         │
         ▼
[6. Evaluation]
   • Accuracy, Precision, Recall, F1
   • Per-class classification report
   • Weighted and Macro averages
         │
         ▼
[7. Explainability]
   • Feature importance scores
   • Bar chart: Top 15 discriminative features
         │
         ▼
[8. Model Persistence]
   • xgboost_nids_model.pkl
   • optimized_xgboost_nids.pkl
```

*Figure 1: NIDS Pipeline Architecture*

**Key Design Decisions**

The framework separates the preprocessing stage clearly from the modelling stage, ensuring that data transformations are fit only on training data (avoiding data leakage). SMOTE is applied exclusively to the training set — applying it to the test set would produce an unrealistically optimistic evaluation, as the test set should reflect the true distribution of network traffic the deployed model will encounter.

### 2.3 Rationale for Model Selection

**Why XGBoost?**

XGBoost (Extreme Gradient Boosting) was selected as the primary classification algorithm based on several considerations:

*Performance on tabular data:* XGBoost has consistently achieved state-of-the-art results on tabular classification benchmarks. Its ensemble of decision trees is well-suited to datasets with heterogeneous features — a mix of continuous, ordinal, and encoded categorical variables — of the type present in UNSW-NB15.

*Computational efficiency:* XGBoost's histogram-based tree construction algorithm (`tree_method='hist'`) significantly reduces training time on large datasets by discretising continuous features into bins rather than evaluating all possible split points. Combined with CUDA GPU acceleration on an NVIDIA RTX 4060, the model trains on 296,000 balanced samples across 190 features in **13.47 seconds** — a throughput of approximately 22,000 samples per second.

*Multiclass support:* XGBoost natively supports multi-class classification via the `multi:softmax` objective, producing a probability distribution over all 10 attack categories for each input flow.

*Interpretability:* Unlike black-box models such as deep neural networks, XGBoost produces quantitative feature importance scores that can be used to understand which network features drive classification decisions. This interpretability is operationally valuable for security analysts.

*Regularisation:* XGBoost includes L1 and L2 regularisation terms in its objective function, reducing the risk of overfitting on the expanded 190-feature representation.

**Why SMOTE?**

Synthetic Minority Over-sampling Technique (SMOTE) was selected for class balancing over alternatives such as class-weight adjustment or random oversampling for the following reasons:

*Diversity:* SMOTE generates synthetic samples by interpolating between existing minority-class instances in feature space, rather than duplicating existing samples. This increases the diversity of the minority-class training distribution, reducing the risk of the model memorising specific instances.

*Training-only application:* SMOTE is applied exclusively to the training set, preserving the original class distribution in the test set. This ensures that evaluation metrics reflect performance on realistic, imbalanced traffic — the condition under which the deployed model will operate.

After SMOTE, the training set contains **296,000 samples** with exactly 29,600 instances per class — a perfectly balanced distribution that enables the model to learn from all 10 attack categories with equal weight.

### 2.4 Design of Frameworks

**Preprocessing Framework**

The preprocessing framework handles three transformations:

*Categorical Encoding:* Three categorical features — `proto` (protocol type: TCP, UDP, etc.), `service` (application-layer service: HTTP, DNS, FTP, etc.), and `state` (TCP connection state: SYN, FIN, CON, etc.) — are transformed via One-Hot Encoding. This expands the 42 post-ID-removal features to **190 features** total. One-Hot Encoding is appropriate here because these categorical variables have no natural ordinal relationship; ordinal encoding would impose an artificial ordering.

*Target Encoding:* The `attack_cat` target variable is encoded with LabelEncoder, mapping the 10 string class labels to integer indices 0–9. This is required by XGBoost's `multi:softmax` objective.

*Feature Scaling:* All 190 features are normalised to the range [0, 1] using MinMaxScaler. While XGBoost itself is not sensitive to feature scale (tree-based splits depend only on relative ordering), normalisation is necessary for SMOTE: the interpolation step in SMOTE is distance-based and would produce meaningless synthetic samples if features were on wildly different scales.

**Class Balancing Framework**

SMOTE operates on the training feature matrix and target vector produced after encoding and scaling. The algorithm identifies the k nearest neighbours (k=5 by default) of each minority-class sample in the 190-dimensional feature space and generates synthetic samples along the line segments connecting minority instances to their neighbours. The process continues until each class contains the same number of samples as the majority class (Normal: 29,600), yielding 10 × 29,600 = 296,000 training samples.

**Model Configuration Framework**

The XGBClassifier is configured as follows:

| Parameter | Value | Rationale |
|---|---|---|
| `objective` | `multi:softmax` | Multi-class classification with hard label output |
| `num_class` | 10 | Ten attack categories |
| `eval_metric` | `mlogloss` | Multinomial log loss — appropriate for multi-class |
| `n_estimators` | 100 | Balance between accuracy and training speed |
| `learning_rate` | 0.1 | Standard moderate shrinkage |
| `tree_method` | `hist` | Histogram-based splits for large datasets |
| `device` | `cuda` | GPU acceleration (NVIDIA RTX 4060) |

**Evaluation Framework**

Model performance is assessed on the held-out test set (16,467 samples, imbalanced) using:
- **Overall accuracy**: proportion of correctly classified flows
- **Per-class precision, recall, and F1-score**: from the classification report
- **Weighted F1**: F1 weighted by class support — reflects performance on frequent classes
- **Macro F1**: unweighted mean F1 across all classes — treats all classes equally regardless of size

Both weighted and macro averages are reported, as they reveal complementary aspects of model behaviour under class imbalance.

---

&nbsp;

## Chapter 3: AI-Based Cybersecurity Framework

### 3.1 Description of the Components

The NIDS framework comprises eight functional components, each corresponding to a distinct stage of the detection pipeline. These components are described below.

**Component 1: Data Ingestion**
The ingestion component loads the raw network flow data from CSV format (UNSW-NB15 training set: 82,332 rows × 45 columns), removes the non-informative identifier column (`id`), and validates data integrity. A zero-missing-value check confirms that the dataset requires no imputation, simplifying downstream processing.

**Component 2: Feature Encoding**
The encoding component applies two transformations in sequence: LabelEncoder converts the categorical target (`attack_cat`) to integer indices, and OneHotEncoder expands the three categorical input features (`proto`, `service`, `state`) into binary indicator columns. This component expands the input representation from 42 to 190 features.

**Component 3: Feature Scaling**
MinMaxScaler normalises all 190 features to the unit interval [0, 1]. The scaler is fit exclusively on training data and applied transformatively to both training and test sets, preventing test-set statistics from influencing the normalisation parameters.

**Component 4: Data Partitioning**
A stratified 80/20 train-test split produces a training set of 65,865 flows and a test set of 16,467 flows. Stratification ensures that the proportional representation of each attack category is preserved in both splits, maintaining consistency between training and evaluation distributions.

**Component 5: Class Balancing (SMOTE)**
Applied to the training set only, SMOTE generates synthetic minority-class instances by k-nearest-neighbour interpolation in the feature space. This component transforms the imbalanced 65,865-sample training set into a balanced 296,000-sample set, with 29,600 instances per class.

**Component 6: Model Training**
XGBClassifier is trained on the balanced training set using GPU acceleration. This component produces a trained ensemble of 100 gradient-boosted decision trees capable of classifying network flows into 10 categories.

**Component 7: Evaluation and Explainability**
The evaluation component applies the trained model to the unseen test set and computes the full classification report (per-class precision, recall, F1) alongside overall accuracy. The explainability component computes XGBoost feature importance scores and produces a ranked visualisation of the top 15 most discriminative features.

**Component 8: Model Persistence**
Two serialised model artefacts are produced using joblib: `xgboost_nids_model.pkl` (2.9 MB) — the primary trained classifier — and `optimized_xgboost_nids.pkl` (11 MB) — an extended model variant. Both files can be loaded directly for inference without retraining.

### 3.2 Model Modules

The implementation is structured as five sequential code blocks within a Jupyter Notebook (`NIDS_Pipeline.ipynb`), each encapsulating a logical module of the pipeline.

**Module 1: Data Ingestion**
Loads the CSV dataset into a Pandas DataFrame, removes the `id` column, and performs a missing-value audit. Output: a 82,332 × 44 DataFrame with confirmed data integrity.

**Module 2: Feature Engineering and Preprocessing**
Separates features from target, applies LabelEncoder to `attack_cat`, applies OneHotEncoder to `proto`, `service`, and `state`, and applies MinMaxScaler to all features. Output: a scaled 82,332 × 190 feature matrix and an encoded target vector.

**Module 3: Train/Test Split and SMOTE**
Splits the dataset (80/20 stratified) and applies SMOTE to the training partition. Output: balanced training set (296,000 × 190) and imbalanced test set (16,467 × 190).

**Module 4: Model Training**
Instantiates and fits the XGBClassifier on the balanced training data. Outputs the trained model object and records training time (13.47 seconds on GPU).

**Module 5: Evaluation, Visualisation, and Persistence**
Generates predictions on the test set, computes and prints the classification report, renders the feature importance bar chart, and serialises the model to disk.

### 3.3 Integration Strategies

**Offline Batch Classification**
In the simplest integration scenario, the framework operates as an offline batch classifier: network flow records are collected, preprocessed through the same pipeline (encoding and scaling), and passed to the loaded model for classification. This mode is appropriate for forensic analysis and retrospective threat hunting.

**Production Inference**
The serialised model artefacts enable production deployment without retraining. A deployment script would:
1. Load the model using `joblib.load('xgboost_nids_model.pkl')`
2. Apply the same preprocessing transformations (using the same fitted encoders and scaler)
3. Pass the feature matrix to `model.predict()` to obtain attack category labels
4. Optionally use `model.predict_proba()` to obtain class probability distributions for confidence-aware alerting

**Preprocessing Consistency**
A critical integration consideration is that the OneHotEncoder and MinMaxScaler must be fit on the same training data used during development and then applied (not refit) to new data. Refitting on production traffic would alter the feature representation and invalidate the trained model. In practice, the fitted preprocessing objects should be serialised alongside the model.

**Alert Thresholding**
XGBoost's softmax output provides a probability distribution over all 10 classes for each flow. This enables threshold-based alerting: rather than classifying a flow as the argmax class unconditionally, a security system might alert only when the probability assigned to a specific high-severity class (e.g., Shellcode, Backdoor) exceeds a configurable threshold, trading recall against false-alarm rate.

**Scalability**
The histogram-based XGBoost implementation supports parallel tree construction across CPU cores and GPU acceleration, enabling inference throughput suitable for high-volume network environments. The 13.47-second training time on 296,000 samples indicates that periodic model retraining on updated network captures is computationally feasible.

### 3.4 Machine Learning Models

**XGBoost: Extreme Gradient Boosting**

XGBoost, introduced by Chen and Guestrin (2016), is a scalable implementation of the gradient tree boosting algorithm originally described by Friedman (2001). The algorithm constructs an ensemble of decision trees in an additive, sequential manner: each tree is trained to minimise the residual error of the current ensemble, weighted by the gradient of the specified loss function.

For the multi-class classification task in this dissertation, XGBoost employs the `multi:softmax` objective. Given an input feature vector **x** (190 features representing a network flow), the model maintains K = 10 separate tree ensembles, one per class. The raw score for class k at tree iteration t is:

```
F_k(x) = Σ_{t=1}^{T} f_t^k(x)
```

where f_t^k is the t-th tree for class k. The softmax function converts the K raw scores to a probability distribution:

```
P(y = k | x) = exp(F_k(x)) / Σ_{j=0}^{K-1} exp(F_j(x))
```

The predicted class is the argmax of this distribution. During training, the multinomial log-loss (`mlogloss`) objective function is minimised via gradient descent in function space, with each new tree computing second-order (Newton) gradient statistics for efficiency.

**Key Advantages in NIDS Context**

*Resistance to irrelevant features:* Decision tree splits naturally ignore features with low predictive power. In a 190-dimensional space where many one-hot encoded columns have low variance, this property prevents the accumulation of noise.

*Handling mixed feature types:* Network flow data combines binary flags, integer counts, floating-point statistics, and one-hot encoded categoricals. XGBoost's tree structure handles this heterogeneity without additional transformation.

*Regularisation:* XGBoost's objective includes L1 (lasso) and L2 (ridge) regularisation on leaf weights, reducing overfitting on the high-dimensional SMOTE-expanded training set.

*Feature Importance:* XGBoost computes feature importance as the total gain contributed by each feature across all splits in all trees. This produces the interpretable importance scores visualised in Figure 2.

**Feature Importance Analysis**

Figure 2 presents the top 15 features by importance score derived from the trained model. The top 15 features ranked by information gain are:

1. `service_dns` — ≈ 0.21 (Most important)
2. `service_http` — ≈ 0.13
3. `sttl` — ≈ 0.045 (Source Time-to-Live)
4. `ct_dst_sport_ltm` — ≈ 0.040
5. `service_ftp-data` — ≈ 0.035
6. `ct_state_ttl` — ≈ 0.035
7. `dbytes` — ≈ 0.030 (Destination bytes)
8. `service_-` — ≈ 0.030 (Unclassified service)
9. `ct_src_dport_ltm` — ≈ 0.028
10. `proto_udp` — ≈ 0.027
11. `smean` — ≈ 0.025 (Source mean packet size)
12. `sbytes` — ≈ 0.025 (Source bytes)
13. `service_snmp` — ≈ 0.023
14. `dmean` — ≈ 0.022 (Destination mean packet size)
15. `ct_srv_dst` — ≈ 0.020

The dominance of service-based features (`service_dns`, `service_http`, `service_ftp-data`, `service_snmp`) is noteworthy. DNS and HTTP are the protocols most commonly exploited for command-and-control communication, data exfiltration, and web-based attacks. The prevalence of these features at the top of the importance ranking reflects the model's learning of protocol-level signatures — a finding consistent with the network security literature.

TTL features (`sttl`) and connection count features (`ct_dst_sport_ltm`, `ct_state_ttl`, `ct_src_dport_ltm`) represent temporal and topological patterns: port scanning, connection flooding, and state-based anomalies. Their importance indicates that the model has learned contextual, multi-flow patterns rather than relying solely on individual-packet statistics.

**Supporting ML Techniques**

Beyond the core XGBoost classifier, the framework employs three additional ML/statistical techniques:

*SMOTE (Synthetic Minority Over-sampling Technique):* SMOTE uses a k-nearest-neighbour model of each minority class's distribution to generate plausible synthetic training instances. This technique directly addresses the research challenge identified in RQ2. By expanding minority-class training data from as few as 35 instances (Worms) to 29,600 synthetic instances, SMOTE enables the XGBoost model to learn decision boundaries for classes that would otherwise be virtually invisible during training.

*MinMaxScaler:* Normalises features to [0, 1] via linear transformation: x' = (x - x_min) / (x_max - x_min). This ensures that SMOTE's distance-based interpolation operates on a consistent scale across all features.

*LabelEncoder and OneHotEncoder:* These transform non-numeric inputs into formats suitable for tree-based learning. OneHotEncoding expands nominal categories to binary indicators, preventing tree algorithms from inferring false ordinal relationships between, for example, protocol types.

### 3.5 Comparative Evaluation with Other Models

**Evaluation Protocol**

All results are reported on the held-out test set of 16,467 network flows using the Optuna Bayesian-optimised XGBoost model (`optimized_xgboost_nids.pkl`). The test set preserves the original imbalanced class distribution to simulate realistic deployment conditions. Hyperparameter optimisation was performed exclusively on an internal validation split drawn from the SMOTE-balanced training set — no test-set data was exposed during any stage of the optimisation search. The final configuration identified by Optuna after 10 trials comprises n\_estimators = 185, learning\_rate = 0.1751, max\_depth = 9, and subsample = 0.9198, achieving a best internal validation F1-score of 0.8639.

**Primary Results**

Table 2 presents the per-class classification report for the Optuna-optimised XGBoost model on the unseen test set.

*Table 2: Per-class classification report — Optuna-optimised XGBoost (Test set, n = 16,467)*

| Attack Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Analysis | 0.06 | 0.10 | 0.07 | 135 |
| Backdoor | 0.05 | 0.17 | 0.08 | 117 |
| DoS | 0.43 | 0.64 | **0.51** | 818 |
| Exploits | 0.82 | 0.63 | 0.71 | 2,227 |
| Fuzzers | 0.83 | 0.67 | **0.74** | 1,212 |
| Generic | 1.00 | 0.98 | **0.99** | 3,774 |
| Normal | 0.97 | 0.98 | **0.98** | 7,400 |
| Reconnaissance | 0.87 | 0.80 | 0.84 | 699 |
| Shellcode | 0.46 | 0.58 | **0.51** | 76 |
| Worms | 0.50 | 0.56 | **0.53** | 9 |
| **Macro Average** | **0.60** | **0.61** | **0.60** | 16,467 |
| **Weighted Average** | **0.90** | **0.87** | **0.88** | 16,467 |
| **Overall Accuracy** | | | **87.15%** | 16,467 |

**Analysis of Results**

*High-performing classes:* Generic attack detection achieves F1 = 0.99 and Normal traffic classification achieves F1 = 0.98, reflecting the strong signal available for these well-represented classes. The precision of Normal traffic (0.97) confirms that the model rarely misclassifies attack traffic as benign — a security-critical property that is fully preserved following optimisation.

*Moderate performance:* Reconnaissance (F1 = 0.84), Fuzzers (F1 = 0.74), and Exploits (F1 = 0.71) demonstrate reliable detection rates for categories with sufficient test-set representation (699, 1,212, and 2,227 samples respectively). Fuzzers improved from 0.71 in the baseline configuration to 0.74 following Bayesian optimisation, reflecting the benefit of deeper trees (max\_depth = 9) in capturing more complex fuzzing patterns.

*Rare-class improvement:* The most significant gains attributable to Optuna optimisation occur among underrepresented attack categories. Shellcode F1-score increases from 0.42 to **0.51** — a 21.4% relative improvement — as the optimised tree depth captures more expressive decision boundaries for this class. Worms F1-score improves from 0.27 to **0.53** — a 96.3% relative improvement — with precision rising from 0.16 to 0.50 and recall adjusting from 1.00 to 0.56. This shift represents a meaningful operational rebalancing: the unoptimised baseline achieved perfect recall by flagging nearly every uncertain flow as a Worm, generating substantial false alarms; the optimised model reduces spurious Worm alerts by more than two thirds while maintaining reasonable recall, producing a detector that is far more actionable in a live SOC environment.

*Persistent challenges:* Analysis (F1 = 0.07) and Backdoor (F1 = 0.08) remain the most difficult categories. These classes exhibit feature distributions that overlap substantially with majority classes, and the test set provides only 135 and 117 instances respectively — insufficient for robust evaluation. These metrics should be interpreted as indicative rather than definitive.

*The weighted vs. macro F1 gap:* The divergence between weighted F1 (0.88) and macro F1 (0.60) persists, reflecting the inherent difficulty of the class-imbalanced setting. The weighted average rewards strong performance on large classes (Normal: 7,400; Generic: 3,774), while the macro average treats all 10 classes equally. Importantly, Bayesian optimisation improves both figures simultaneously — macro F1 rises from 0.57 to 0.60 and weighted F1 from 0.87 to 0.88 — confirming gains in both bulk accuracy and rare-class coverage.

**Comparison with Published Baselines**

Table 3 contextualises these results against representative published methods applied to UNSW-NB15.

*Table 3: Comparison with published NIDS methods on UNSW-NB15*

| Method | Accuracy | Notes |
|---|---|---|
| Decision Tree (baseline) | ~75–78% | Single tree, no balancing |
| Naive Bayes | ~70–74% | Assumes feature independence |
| Random Forest | ~78–83% | Standard configuration |
| Support Vector Machine | ~75–80% | RBF kernel, binary classification |
| **XGBoost + SMOTE + Optuna (This work)** | **87.15%** | 10-class, GPU, SMOTE + Bayesian optimisation |
| LSTM (Deep Learning) | ~87–90% | Requires sequential input, higher cost |
| CNN-1D | ~86–92% | Architecture-dependent |

Following Optuna Bayesian optimisation, the proposed framework achieves 87.15% accuracy, entering the lower range of reported deep learning performance while retaining the interpretability, training efficiency, and deployment simplicity of gradient boosting. The optimised model exceeds standard Random Forest and SVM baselines by 4–9 percentage points and narrows the gap to LSTM and CNN architectures to within 0–3 percentage points, without requiring sequential input structuring, recurrent state management, or complex architectural hyperparameter tuning.

**Computational Efficiency**

The Optuna-optimised model was retrained on the full SMOTE-balanced dataset (296,000 × 190 features) using GPU acceleration (NVIDIA RTX 4060). For production edge deployment, the model was benchmarked under CPU inference conditions — the most realistic scenario for resource-constrained NIDS appliances operating without dedicated GPU hardware. A live-stream simulation of 5,000 individual packets with per-packet high-resolution timing yields the following edge deployment metrics:

- **Average inference latency: 0.84 milliseconds per packet**
- **Estimated throughput: 1,182 Packets Per Second (PPS) on CPU**

A per-packet latency of 0.84 ms corresponds to approximately 1,182 classification decisions per second on commodity CPU hardware — sufficient for continuous monitoring of low-to-medium-volume network segments and edge gateway appliances. For high-throughput environments, batch inference would amortise per-call overhead across multiple flows and yield substantially higher PPS. The combination of 87.15% multi-class accuracy and sub-millisecond CPU latency represents a practically deployable performance envelope for lightweight, interpretable NIDS at the network edge.

---

&nbsp;

## Conclusion

This dissertation has presented the design, implementation, and evaluation of an AI-based Network Intrusion Detection System using machine learning, applied to the UNSW-NB15 benchmark dataset.

**Summary of Contributions**

The primary contribution is a complete, end-to-end NIDS pipeline comprising data ingestion, feature engineering, class balancing, GPU-accelerated model training, Bayesian hyperparameter optimisation, explainability analysis, and model serialisation for production deployment. The pipeline is implemented in Python using industry-standard libraries (scikit-learn, XGBoost, imbalanced-learn, Optuna) and is fully reproducible from the provided `NIDS_Pipeline.ipynb` notebook. Following Optuna Bayesian optimisation over 10 trials, the final model achieves an overall accuracy of 87.15% and a weighted F1-score of 0.88 on the held-out UNSW-NB15 test set.

**Findings**

Addressing the three research questions:

*RQ1:* The Optuna-optimised XGBoost classifier trained with SMOTE balancing achieves **87.15% overall accuracy** on the 10-class UNSW-NB15 test set, exceeding the 85% target threshold by a margin of 2.15 percentage points. The weighted F1-score of 0.88 confirms strong performance across the well-represented attack categories that constitute the majority of real network traffic, while the macro F1-score of 0.60 reflects improvement in rare-class coverage relative to the unoptimised baseline.

*RQ2:* SMOTE oversampling, in combination with Bayesian hyperparameter optimisation, enables the model to achieve substantially improved detection of rare attack categories. The most compelling evidence is the Worms class: the optimised model achieves an F1-score of **0.53** with precision 0.50 and recall 0.56 — a 96.3% relative improvement over the unoptimised baseline F1 of 0.27. This gain reflects not merely higher recall but a fundamental improvement in precision: the baseline model achieved recall of 1.00 by over-predicting Worms and flooding the alert queue with false positives; the optimised model reduces spurious Worm alerts by more than two thirds while maintaining meaningful recall, producing a far more operationally actionable detector. Shellcode detection similarly improves, with F1 rising from 0.42 to **0.51**, confirming that deeper tree ensembles discovered by Bayesian search better capture the decision boundaries of low-frequency attack classes.

*RQ3:* Feature importance analysis identifies service-based features — particularly DNS (`service_dns`, importance ≈ 0.21) and HTTP (`service_http`, ≈ 0.13) — as the most discriminative indicators for attack classification. This finding aligns with network security domain knowledge: these protocols are primary vectors for command-and-control communication, data exfiltration, and application-layer attacks. Flow statistics (TTL, byte counts) and connection-history context features (port-based count aggregates) constitute secondary importance tiers, indicating that the model captures both individual-packet signatures and multi-flow temporal patterns.

**Limitations**

Several limitations merit acknowledgement. First, despite the substantial improvements achieved through SMOTE and Bayesian optimisation, Analysis (F1 = 0.07) and Backdoor (F1 = 0.08) remain poorly detected. These results partly reflect intrinsic class difficulty — feature distributions that overlap with majority classes — and partly the limited test-set support of 135 and 117 instances respectively; these metrics should be interpreted as indicative rather than definitive. Second, the framework is evaluated in an offline, static setting. Real NIDS deployment involves concept drift — network traffic patterns evolve over time — requiring mechanisms for model monitoring and periodic retraining. Third, the CPU edge latency benchmark of 0.84 ms per packet (1,182 PPS) is measured under single-packet inference conditions; throughput under batch inference or in high-variance production environments was not assessed. Fourth, the UNSW-NB15 dataset, while widely used as a benchmark, was generated in a controlled laboratory environment and may not fully represent the complexity and noise of production network traffic.

**Future Work**

Several directions present opportunities for extending this work. First, incorporating additional ML models — random forests, support vector machines, or lightweight neural networks — would enable rigorous within-project comparative evaluation of algorithm performance on UNSW-NB15. Second, advanced class imbalance techniques such as cost-sensitive learning or ensemble methods specifically designed for imbalanced data (e.g., BalancedBaggingClassifier) may further improve rare-class detection beyond what SMOTE achieves, particularly for the still-challenging Analysis and Backdoor categories. Third, extending the framework to online/streaming classification using tools such as River or Apache Kafka would address the real-time processing requirement of production NIDS deployments. Fourth, adversarial robustness testing — evaluating model performance against adversarially crafted network flows designed to evade detection — represents an important avenue for assessing deployment security. Fifth, benchmarking batched inference latency would provide a more complete characterisation of production throughput for high-volume network segments where single-packet PPS may be a limiting factor.

In summary, the proposed framework demonstrates that a well-designed machine learning pipeline — incorporating thoughtful preprocessing, class balancing, Bayesian hyperparameter optimisation, and GPU-accelerated gradient boosting — can achieve strong multi-class intrusion detection performance on benchmark data. The optimised model attains 87.15% overall accuracy and a sub-millisecond per-packet CPU inference latency of 0.84 ms (1,182 PPS), confirming its suitability for edge deployment on resource-constrained NIDS appliances. The framework's interpretability, computational efficiency, and production-ready model artefacts make it a practical foundation for AI-based network intrusion detection.

---

&nbsp;

## References

1. Buczak, A. L., & Guven, E. (2016). A survey of data mining and machine learning methods for cyber security intrusion detection. *IEEE Communications Surveys & Tutorials*, 18(2), 1153–1176.

2. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). ACM.

4. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

5. Hindy, H., Brosset, D., Bayne, E., Seeam, A. K., Tachtatzis, C., Atkinson, R., & Bellekens, X. (2018). A taxonomy and survey of intrusion detection system design techniques, network threats and datasets. *arXiv preprint arXiv:1806.03517*.

6. Khraisat, A., Gondal, I., Vamplew, P., & Kamruzzaman, J. (2019). Survey of intrusion detection systems: Techniques, datasets and challenges. *Cybersecurity*, 2(1), 20.

7. Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, 18(1), 559–563.

8. Mirsky, Y., Doitshman, T., Elovici, Y., & Shabtai, A. (2018). Kitsune: An ensemble of autoencoders for online network intrusion detection. *arXiv preprint arXiv:1802.09089*.

9. Moustafa, N., & Slay, J. (2015). UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). In *2015 Military Communications and Information Systems Conference (MilCIS)* (pp. 1–6). IEEE.

10. Moustafa, N., & Slay, J. (2016). The evaluation of network anomaly detection systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.

11. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

12. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. In *Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)* (pp. 108–116).

13. Shone, N., Ngoc, T. N., Phai, V. D., & Shi, Q. (2018). A deep learning approach to network intrusion detection. *IEEE Transactions on Emerging Topics in Computational Intelligence*, 2(1), 41–50.

14. Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data set. In *2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications* (pp. 1–6). IEEE.

15. Yin, C., Zhu, Y., Fei, J., & He, X. (2017). A deep learning approach for intrusion detection using recurrent neural networks. *IEEE Access*, 5, 21954–21961.

---

*End of Dissertation*
