# Credit Risk Modelling – Expected Loss Engine (PD, LGD, EAD, IFRS 9)

A credit risk engine that estimates the **Expected Loss** of a loan under the IFRS 9 framework:

**Expected Loss (EL) = PD × LGD × EAD**

- **PD** – Probability of Default
- **LGD** – Loss Given Default
- **EAD** – Exposure at Default

The project covers the full workflow on Lending Club data: data cleaning, target engineering, EDA, model comparison, GPU training, interpretability and a Streamlit dashboard.

**Team (Group 2F11, Thapar Institute of Engineering & Technology):** Vaibhav Sharma, Aman Jain, Yuvraj Krishan Puri

---

## Highlights

- Cleaned **2.26M** Lending Club loans down to **1.35M** completed loans (Fully Paid, Charged Off or Default).
- Built separate targets for PD, LGD and EAD and combined them into an expected-loss figure for each loan.
- The PD model (calibrated, GPU-accelerated **XGBoost**) scored **0.955 ROC-AUC**, beating Random Forest and Logistic Regression.
- It catches **76%** of defaulting loans while approving **95%** of good borrowers.
- The LGD model uses an **AutoGluon** weighted ensemble.
- A **Streamlit** dashboard returns PD, LGD, expected loss and an approve / reject recommendation for a loan applicant.

---

## Workflow

| Step | Description |
|------|-------------|
| 1. Data loading | Lending Club accepted loans 2007–2018 Q4 (`accepted_2007_to_2018Q4.csv.gz`), 2,260,701 rows |
| 2. Data cleaning | Keep completed loans only (Fully Paid, Charged Off, Default): 1,345,350 rows |
| 3. Target engineering | PD target (1 = default, 0 = fully paid); LGD = 1 − (net recoveries ÷ funded amount), clipped to 0–1; EAD = funded amount − principal repaid, for defaulted loans |
| 4. Leakage control | Remove post-outcome columns (payments, recoveries, collection fees) so models only see information available at origination |
| 5. Encoding and EDA | Categorical encoding, missing values, default-rate and loss distributions |
| 6. PD models | Logistic Regression vs Random Forest vs XGBoost, SMOTE experiments, randomized hyperparameter search, stacking, probability calibration |
| 7. LGD models | XGBoost, LightGBM, Random Forest and Ridge regressors, then AutoGluon `TabularPredictor` (weighted ensemble) |
| 8. Interpretability | SHAP values and feature importance |
| 9. Expected loss | EL = PD × LGD × EAD for each applicant, with an approve / reject recommendation (reject when EL exceeds 10% of the loan amount) |
| 10. Deployment | Models saved with joblib and AutoGluon; Streamlit app served from Colab through pyngrok |

---

## Results

### Probability of Default (test set)

| Model | ROC-AUC |
|-------|---------|
| **XGBoost (calibrated, CUDA)** | **0.955** |
| Random Forest | 0.951 |
| Logistic Regression | 0.947 |

The XGBoost model catches **76%** of defaulting loans while approving **95%** of good borrowers.

---

## Tech Stack

| Area | Tools |
|------|-------|
| Data | pandas, NumPy, CuPy (GPU) |
| Machine learning | scikit-learn, XGBoost (CUDA), LightGBM, cuML, imbalanced-learn (SMOTE) |
| AutoML | AutoGluon Tabular |
| Interpretability | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | Streamlit, pyngrok |
| Runtime | Python, PyTorch (GPU check), Google Colab with GPU |

---

## Repository Structure

| File | Purpose |
|------|---------|
| `AIProject.ipynb` | Complete pipeline: loading, cleaning, targets, EDA, PD and LGD modelling, SHAP, expected loss and the Streamlit app |
| `LICENSE` | MIT License |

---

## Getting Started

1. Download the Lending Club accepted-loans file `accepted_2007_to_2018Q4.csv.gz` (available on Kaggle) and upload it to Google Drive.
2. Open `AIProject.ipynb` in **Google Colab** with a **GPU runtime**.
3. Update the dataset path in the loading cells to match your Drive (the notebook uses `/content/drive/MyDrive/AI PROJECT/accepted_2007_to_2018Q4.csv.gz`).
4. Run the cells in order. Trained models are saved to Drive (`PD_Risk_Engine_Models` and `AutoGluon_LGD_TopModels`).
5. Run the Streamlit cells to write `app.py` and start the dashboard. Add your own ngrok auth token where marked to get a public link.

**Note:** the full dataset needs a high-RAM runtime. The notebook reads it in chunks of 100,000 rows to keep memory usage down.

---

## License

MIT License. See [`LICENSE`](LICENSE).
