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


📌 **ملخص مشروع خوارزميات التحسين – OP**

**فكرة المشروع:**

المطلوب نعمل مشروع تعلم آلي يدرس كيف تتأثر نماذج التصنيف لما تتغير البيانات مع مرور الوقت، وكيف نتعامل مع ظهور فئات جديدة لم تكن موجودة سابقاً.

**المطلوب تنفيذه على مراحل:**

1️⃣ **تجهيز البيانات:**
اختيار مجموعة بيانات مناسبة، تنظيفها وتجهيزها، وتقسيمها إلى بيانات قديمة وجديدة.

2️⃣ **محاكاة التغييرات:**
نعمل أربع حالات:
- تغير خصائص البيانات.
- تغير نسب الفئات.
- تغير العلاقة بين الخصائص والنتائج.
- ظهور فئة جديدة لم تكن موجودة بالتدريب السابق.

3️⃣ **اختيار الخصائص:**
استخدام خوارزميات التحسين لاختيار أهم الخصائص التي تساعد النموذج على التصنيف.

4️⃣ **تدريب النماذج وتحسينها:**
تجربة نماذج تصنيف مختلفة، ومقارنة أدائها، واستخدام خوارزميات التحسين لضبط أفضل إعداداتها.

5️⃣ **تفسير النتائج:**
استخدام SHAP أو LIME لمعرفة مدى تأثير كل خاصية على قرارات النموذج، وإنشاء مجموعة بيانات جديدة من قيم التفسير.

6️⃣ **إعادة التدريب والتقييم:**
تدريب نموذج جديد باستخدام قيم SHAP، ثم مقارنة نتائجه مع النماذج السابقة في الحالات الأربع.

7️⃣ **التقرير النهائي:**
تجميع الأكواد والبيانات والنماذج والنتائج والجداول وكتابة التقرير النهائي.

**طريقة العمل بيننا:**
- كل عضو يشتغل على الجزء المتفق عليه.
- نرفع الأكواد والملفات على GitHub.
- كل عضو يعمل على Branch خاص فيه.
- نفتح Pull Request عند الانتهاء.
- تتم مراجعة التعديلات قبل دمجها في الفرع الرئيسي main.

📅 **آخر موعد للتسليم: 1/1/2027**

مهم جداً نتعاون ونوثق كل خطوة ونتأكد أن جميع أجزاء المشروع متكاملة.

## Part 1 - Data preparation (UNSW-NB15)
- Script: `src/part1_data_prep.py` (runs top to bottom, Google Colab or local). Settings are in `src/config.py` (SEED = 42).
- Raw data: download the 4 raw CSV files (`UNSW-NB15_1..4.csv`) and `NUSW-NB15_features.csv` from UNSW Canberra into `datasets/raw/`. Data is not stored in this repo.
- Processed splits, `arrays.npz` and `preprocessor.joblib` are shared on the team Google Drive (ask Samira for access).
- Label map: Normal 0, Generic 1, Exploits 2, Fuzzers 3, DoS 4, Reconnaissance 5 (emerging class). The four rare classes (Analysis, Backdoors, Shellcode, Worms) are kept in a separate file and are not used in the experiments.
- Documentation: `reports/Part1_stepBYstep_EN.docx` (step by step, English) and `reports/Part1_Report_Material_EN.docx` (report material, English).
- Part 1 results: `results/part1/ks_px.csv` (KS statistics for the P(X) scenario).

## Part 2 - Genetic Algorithm Feature Selection

### Objective
Apply a Genetic Algorithm (GA) to select relevant features and reduce the number of input features while maintaining classification performance.

### Implementation
- `src/ga_core.py`: Reusable Genetic Algorithm implementation.
- `src/ga_feature_selection.py`: GA feature selection workflow.
- `src/ga_feature_selection_improved.py`: Improved GA experiments.
- `src/create_selected_csv.py`: Generates the final selected datasets.
- `src/verify_task7.py`: Verifies the generated datasets.

- `src/ga_lambda_experiment_refactored.py`: Runs GA experiments with different fitness modes, lambda values, and random seeds.

### Final Feature Selection
The final feature selection was performed using a Grouped Genetic Algorithm.

The initial selected feature set contained 12 encoded features. An ablation experiment was then conducted by removing `num__dtcpb`.

The final feature set contains 11 encoded features. Removing `num__dtcpb` maintained approximately the same Macro-F1 performance while reducing the number of features.

| Feature Set | Mean Macro-F1 | Standard Deviation |
|---|---:|---:|
| 12 features | 0.75527 | 0.00344 |
| 11 features (without `num__dtcpb`) | 0.75540 | 0.00194 |

The final selection is stored in:

`results/part2/selected_final.json`

### Generated Datasets
Run the following command to generate the selected datasets:

`python src/create_selected_csv.py`

The script generates:
- `selected_train.csv`
- `selected_validation.csv`
- `selected_old_test.csv`
- `selected_new.csv`

All files are saved in `results/part2/final_dataset/`.

**Note:** Feature values in these CSV files are encoded and standardized using the Part 1 preprocessor. They are not raw feature values.

### Dataset Verification
Run:

`python src/verify_task7.py`

The verification checks feature columns, dataset shapes, feature values, and labels against the original processed arrays.

All four generated datasets passed verification.

### Experimental Results
### Ablation Experiment - Fitness Function Comparison

The refactored Genetic Algorithm experiment supports two fitness modes:

- **Original:** Optimizes Macro-F1 with a penalty based on the number of selected feature groups.
- **Rareclass:** Optimizes Macro-F1 while giving additional importance to the minimum class F1 score.

The experiment is controlled using the following parameters:

- `--seed`: Random seed used for reproducibility.
- `--lambda-value`: Feature selection penalty. Supported values are 0, 0.02, 0.05, and 0.1.
- `--fitness-mode`: Selects either `original` or `rareclass`.

**Example commands:**

```bash
python src/ga_lambda_experiment_refactored.py --seed 42 --lambda-value 0.05 --fitness-mode original
```

```bash
python src/ga_lambda_experiment_refactored.py --seed 42 --lambda-value 0.05 --fitness-mode rareclass
```

The script requires the processed training and validation arrays and their feature names. These files must be available locally under `datasets/splits/`:

- `arrays.npz`
- `feature_names.json`

The experiment results are saved under:

`results/part2/lambda_experiments/`

#### Results - Seed 42, Lambda 0.05

| Metric | Baseline | Original | Rareclass |
|---|---:|---:|---:|
| Macro-F1 | 0.74856 | 0.79523 | 0.79291 |
| Minimum Class F1 | - | 0.36394 | 0.34753 |
| Selected Groups | - | 10 | 10 |
| Runtime (seconds) | - | 1668.77 | 721.69 |

Both fitness modes improved Macro-F1 compared with the baseline.

For this particular seed, the original fitness mode achieved slightly higher Macro-F1 and minimum class F1 than the rareclass mode.

**Note:** Fitness values from the two modes should not be directly compared because they use different objective functions. These results represent one seed and should not be interpreted as multi-seed averages.
