# Optimization Algorithms Course Project

## Project Title
Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI.

## Project Description
This project investigates how machine learning classification models respond to changes in data distributions over time and the appearance of previously unseen classes.

The project explores the use of optimization algorithms, feature selection, and Explainable Artificial Intelligence (XAI) to improve classification performance and robustness under different distribution shift scenarios.

## Project Objectives
- Analyze feature distribution shift P(X).
- Analyze label distribution shift P(Y).
- Investigate concept drift P(Y|X).
- Detect and handle emerging classes.
- Apply optimization algorithms for feature selection and hyperparameter tuning.
- Use SHAP or LIME to explain model predictions.
- Retrain classification models using XAI attribution values.
- Compare model performance using suitable evaluation metrics.

## Project Scenarios
1. Covariate Shift (P(X)).
2. Label Distribution Shift (P(Y)).
3. Concept Drift (P(Y|X)).
4. Emerging Classes.

## Optimization Algorithms
- Genetic Algorithm (GA).
- Particle Swarm Optimization (PSO).
- Simulated Annealing (SA).
- Gradient Descent (GD).
- Stochastic Gradient Descent (SGD).
- Newton's Method.

## Tools and Technologies
- Python
- Machine Learning
- Scikit-learn
- SHAP / LIME
- Git and GitHub
- Data Visualization

## Project Structure
- datasets/ : Original and processed datasets.
- notebooks/ : Data analysis and experiments.
- src/ : Python source code.
- models/ : Trained machine learning models.
- xai_datasets/ : Datasets generated from XAI attribution values.
- results/ : Experimental results and evaluation metrics.
- reports/ : Final project report.

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- Macro F1-score
- Execution Time
- Convergence Behavior

## Team Members
1. Abdulrahman
2. Sadeel
3. Lana
4. Samira
5. Abdulaziz

## Submission Deadline
January 1, 2027.

## Project Status
In Progress.

## Project Summary (OP)

**Project idea:**

We need to build a machine learning project that studies how classification models are affected when data changes over time, and how to handle the appearance of classes that did not exist before.

**Stages:**

1. **Data preparation:**
Choose a suitable dataset, clean and prepare it, and split it into old and new data.

2. **Simulating changes:**
Create four cases:
- A change in the feature distributions.
- A change in the class proportions.
- A change in the relationship between features and labels.
- The appearance of a new class that was not present in the earlier training data.

3. **Feature selection:**
Use optimization algorithms to select the most important features that help the model classify.

4. **Model training and tuning:**
Try different classification models, compare their performance, and use optimization algorithms to tune their best settings.

5. **Explaining the results:**
Use SHAP or LIME to measure how much each feature influences the model's decisions, and create a new dataset from the explanation values.

6. **Retraining and evaluation:**
Train a new model using the SHAP values, then compare its results with the earlier models in the four cases.

7. **Final report:**
Collect the code, data, models, results, and tables, and write the final report.

**How we work together:**
- Each member works on the agreed part.
- We upload code and files to GitHub.
- Each member works on their own branch.
- We open a Pull Request when finished.
- Changes are reviewed before being merged into the `main` branch.

**Final deadline: January 1, 2027.**

It is very important that we cooperate, document every step, and make sure all parts of the project fit together.

## Part 1 - Data preparation (UNSW-NB15)
- Script: `src/part1_data_prep.py` (runs top to bottom, Google Colab or local). Settings are in `src/config.py` (SEED = 42).
- Raw data: download the 4 raw CSV files (`UNSW-NB15_1..4.csv`) and `NUSW-NB15_features.csv` from UNSW Canberra into `datasets/raw/`. Data is not stored in this repo.
- Processed data is included in this repo: `datasets/splits/` (`arrays.npz`, `concept_drift.npz`, `feature_names.json`, `label_map.json`) and `models/preprocessor.joblib`. The intermediate parquet files and the raw data are too large for GitHub and stay on the team Google Drive (ask Samira for access).
- Label map: Normal 0, Generic 1, Exploits 2, Fuzzers 3, DoS 4, Reconnaissance 5 (emerging class). The four rare classes (Analysis, Backdoors, Shellcode, Worms) are kept in a separate file and are not used in the experiments.
- Documentation: `reports/Part1_stepBYstep_EN.docx` (step by step, English) and `reports/Part1_Report_Material_EN.docx` (report material, English).
- Part 1 results: `results/part1/ks_px.csv` (KS statistics for the P(X) scenario).

## Part 2 - Genetic Algorithm Feature Selection

### 1. Objective

The objective of Part 2 is to apply Genetic Algorithm (GA) optimization to select the most relevant features from the UNSW-NB15 dataset.

The main goals are:

- Reduce the number of input features.
- Maintain or improve classification performance.
- Identify important feature groups.
- Evaluate the stability of the selected features across different random seeds.
- Compare different fitness function approaches.

### 2. Methodology

A Grouped Genetic Algorithm was used for feature selection.

Instead of selecting individual encoded features independently, the algorithm selects groups of features that belong to the same original feature. This helps preserve the relationship between categorical features and their encoded representations.

The selected feature groups are evaluated using a Random Forest classifier, with Macro-F1 as the main evaluation metric.

The fitness function used in the original fitness mode is:

$$
Fitness = Macro\text{-}F1 - \lambda \times \frac{\text{Number of Selected Groups}}{\text{Total Number of Groups}}
$$

The parameter $\lambda$ controls the penalty applied to selecting more feature groups.

### 3. Implementation

The following scripts were developed for Part 2:

| Script | Description |
|---|---|
| `src/ga_core.py` | Reusable Genetic Algorithm implementation. |
| `src/ga_feature_selection.py` | Main GA feature selection workflow. |
| `src/ga_feature_selection_improved.py` | Improved GA experiments. |
| `src/create_selected_csv.py` | Generates datasets using selected features. |
| `src/verify_task7.py` | Verifies the generated datasets. |
| `src/ga_lambda_experiment_refactored.py` | Compares different fitness modes, lambda values, and random seeds. |
| `src/ga_feature_selection_stability.py` | Runs Grouped GA feature selection with configurable random seeds. |
| `src/multi_seed_evaluation.py` | Evaluates selected feature sets across multiple Random Forest seeds. |
| `src/create_final_selection.py` | Generates the final feature selection after removing `num__dtcpb`. |

### 4. Genetic Algorithm Configuration

For the Grouped GA stability experiment, the following configuration was used:

| Parameter | Value |
|---|---:|
| Population Size | 10 |
| Generations | 10 |
| Tournament Size | 3 |
| Crossover Rate | 0.8 |
| Mutation Rate | 0.0243902439 |
| Elite Size | 2 |
| Lambda | 0.1 |
| Random Seed | 42 |
| Classifier | Random Forest |
| Number of Estimators | 50 |
| Evaluation Metric | Macro-F1 |
| Chromosome Length | 41 |
| Selection Unit | Original Feature Groups |

### 5. Final Feature Selection

The Grouped Genetic Algorithm initially selected 12 encoded features.

Afterward, an additional evaluation was performed to investigate whether removing `num__dtcpb` would affect classification performance.

The comparison showed that removing this feature maintained approximately the same Macro-F1 performance while reducing the feature count from 12 to 11.

#### Final Selected Features

The final selected 11 encoded features are:

1. `num__sbytes`
2. `num__Dload`
3. `num__Spkts`
4. `num__Dpkts`
5. `num__dwin`
6. `num__smeansz`
7. `num__dmeansz`
8. `num__synack`
9. `num__ct_flw_http_mthd`
10. `num__ct_src_dport_ltm`
11. `num__ct_dst_src_ltm`

The removed feature was:

- `num__dtcpb`

#### Feature Selection Comparison

The two feature sets were evaluated using five random seeds:

`42, 7, 21, 100, 2026`

| Feature Set | Number of Features | Mean Macro-F1 | Std Macro-F1 |
|---|---:|---:|---:|
| Grouped GA (12 features) | 12 | 0.75527 | 0.00344 |
| Without `num__dtcpb` (11 features) | 11 | 0.75540 | 0.00194 |

#### Observation

Removing `num__dtcpb` resulted in almost identical average Macro-F1 performance.

The 11-feature set achieved a slightly higher mean Macro-F1 and a lower standard deviation across the five seeds.

Therefore, the 11-feature set was selected as the final feature set because it reduces the number of features without a meaningful loss in classification performance.

### 6. Multi-Seed Evaluation

To evaluate the stability of the selected feature sets, the Random Forest evaluation was repeated with five different random seeds on the validation split. The GA selection itself (`results/part2/stability/seed_42/ga_result.json`) was run once, with seed 42, and the 12 selected features come from that run.

Seeds used:

- 42
- 7
- 21
- 100
- 2026

Three configurations were compared:

1. Baseline using all 192 features.
2. Grouped GA using 12 selected features.
3. Reduced feature set using 11 features after removing `num__dtcpb`.

#### Multi-Seed Results

| Configuration | Mean Macro-F1 | Std Macro-F1 | Number of Features |
|---|---:|---:|---:|
| Baseline | 0.74680 | 0.00213 | 192 |
| Grouped GA | 0.75527 | 0.00344 | 12 |
| Final Selection | 0.75540 | 0.00194 | 11 |

#### Discussion

The results show that both GA-selected feature sets achieved higher average Macro-F1 than the baseline using all 192 features.

The final 11-feature set maintained the performance of the 12-feature set while using one fewer feature.

This indicates that the Genetic Algorithm successfully reduced the feature space while maintaining classification performance.

### 7. Fitness Function Comparison

An additional experiment was conducted to compare different fitness function approaches.

The experiment used:

- Random Forest classifier.
- Random Seed: 42.
- Lambda: 0.05.
- Original feature groups.
- 10 selected feature groups for the optimized configurations.

Three configurations were compared:

1. Baseline.
2. Original Fitness Function.
3. Rareclass Fitness Function.

The two fitness modes are:

- **Original:** Optimizes Macro-F1 with a penalty based on the number of selected feature groups.
- **Rareclass:** Optimizes Macro-F1 while giving additional importance to the minimum class F1 score.

#### Results

| Metric | Baseline | Original Fitness | Rareclass Fitness |
|---|---:|---:|---:|
| Macro-F1 | 0.74856 | 0.79523 | 0.79291 |
| Minimum Class F1 | - | 0.36394 | 0.34753 |
| Selected Groups | - | 10 | 10 |
| Runtime (seconds) | - | 1668.77 | 721.69 |

#### Discussion

The Original Fitness Function achieved the highest Macro-F1 score of 0.79523.

The Rareclass Fitness Function achieved a Macro-F1 score of 0.79291 with a shorter execution time.

The Original Fitness Function achieved a slightly higher minimum class F1 score, while the Rareclass Fitness Function required less execution time.

**Important clarification:** The 0.79523 result belongs to a separate experiment using lambda = 0.05 and 10 selected original feature groups. It is not the result of the final 11-feature selection.

Similarly, the 0.75527 and 0.75540 results represent the five-seed evaluation of the 12-feature and 11-feature sets, respectively. These results belong to a separate evaluation experiment.

**Note:** Fitness values from the two modes should not be directly compared because they use different objective functions. These results represent one seed and should not be interpreted as multi-seed averages.

#### Reproducing this experiment

The experiment is controlled using the following parameters:

- `--seed`: Random seed used for reproducibility.
- `--lambda-value`: Feature selection penalty. Supported values are 0, 0.02, 0.05, and 0.1.
- `--fitness-mode`: Selects either `original` or `rareclass`.

```bash
python src/ga_lambda_experiment_refactored.py --seed 42 --lambda-value 0.05 --fitness-mode original
python src/ga_lambda_experiment_refactored.py --seed 42 --lambda-value 0.05 --fitness-mode rareclass
```

The script requires the processed training and validation arrays and their feature names. These files must be available locally under `datasets/splits/`:

- `arrays.npz`
- `feature_names.json`

The experiment results are saved under `results/part2/lambda_experiments/`.

### 8. Generated Datasets and Verification

Run the following command to generate the selected datasets:

`python src/create_selected_csv.py`

The script generates:
- `selected_train.csv`
- `selected_validation.csv`
- `selected_old_test.csv`
- `selected_new.csv`

All files are saved in `results/part2/final_dataset/`. `selected_old_test.csv` and `selected_new.csv` are large, so they are not tracked in Git and must be generated with the command above.

**Note:** Feature values in these CSV files are encoded and standardized using the Part 1 preprocessor. They are not raw feature values.

To verify the generated datasets, run:

`python src/verify_task7.py`

The verification checks feature columns, dataset shapes, feature values, and labels against the original processed arrays. All four generated datasets passed verification.

Both scripts need `arrays.npz` and `feature_names.json` under `datasets/splits/` (see Part 1).

### 9. Results and Output Files

The main output files generated during Part 2 include:

| File | Description |
|---|---|
| `results/part2/selected_final.json` | Final selected feature set and 12-versus-11 feature comparison. |
| `results/part2/stability/seed_42/ga_result.json` | Grouped GA results for Seed 42. |
| `results/part2/multi_seed_results.json` | Multi-seed evaluation results. |
| `results/part2/lambda_experiments/` | Fitness mode and lambda experiment results. |
| `results/part2/final_dataset/` | Selected feature datasets and `selected_features.txt`. |

These files contain the selected features, experiment configurations, and evaluation metrics.

### 10. Conclusion

The Genetic Algorithm successfully reduced the number of input features from 192 to 11 while improving the average Macro-F1 compared with the baseline.

The comparison between the 12-feature and 11-feature sets showed that removing `num__dtcpb` maintained approximately the same classification performance and reduced the variability across the five random seeds.

The fitness function comparison also demonstrated that different fitness approaches can provide different trade-offs between classification performance, minority-class performance, and execution time.

Overall, the results demonstrate that Grouped Genetic Algorithm feature selection can reduce the feature space while maintaining classification performance.
