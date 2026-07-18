# Liver Disease Classification using K-Nearest Neighbors (KNN)

This project uses the Indian Liver Patient Dataset (ILPD) to classify patients with liver disease using the KNN algorithm. It includes EDA, model training, accuracy comparisons, and a documented data quality correction.

## Dataset Details
- Source: ILPD from UCI Repository
- Records: 583
- Features: Age, Gender, Total Bilirubin, Direct Bilirubin, Alkaline Phosphatase, SGPT, SGOT, Total Proteins, Albumin, A/G Ratio
- Target: Liver disease status (`1` = Patient, `2` = Healthy)
- **Data quality note:** the original CSV had 6 column headers mismatched against the real lab values they represented (e.g. a column labeled "Total Proteins" actually held Alkaline Phosphatase-scale readings). This was found by checking each column's value range against known clinical reference ranges, and corrected before analysis. It had no effect on model accuracy - KNN uses raw values regardless of column name - but would have made every feature description factually backwards if left uncorrected. 13 duplicate rows were also found and disclosed (not removed, to keep results consistent with what's reported).

## Tools Used
- Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn)
- VS Code
- MS Word (for report)

## Model
- Algorithm: K-Nearest Neighbors (KNN)
- Best accuracy: **68% at K=3**
- Explored K=3, 7, 15 for performance comparison
- Note: the dataset is imbalanced (416 Patient vs 167 Healthy), so a model that
  always guesses "Patient" would already score ~71% accuracy. Applying SMOTE to
  the training data raised the model's recall on the minority (Healthy) class
  from ~44% to ~65-76%, but lowered overall accuracy to ~60% - a real trade-off
  between accuracy and catching minority-class cases, not a bug. See the script
  output and report Section 9a for the full before/after comparison.

## Files
- `final_project.py`: Main Python script
- `Indian Liver Patient Dataset (ILPD).csv`: Dataset (with corrected column headers)
- `Data_science_for_buisness_final_project.docx`: Report

## Future Work
- Try other classifiers (SVM, Random Forest, Gradient Boosting) - may handle the
  class overlap and enzyme-value skew better than a purely distance-based method
- Try Manhattan or Minkowski distance instead of the default Euclidean distance
- Resolve the 13 duplicate rows and re-run with k-fold cross-validation for a
  more reliable accuracy estimate than a single train/test split

## 👤 Author
Vikramaditya Singh Chauhan
