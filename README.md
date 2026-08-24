# Netflix Customer Churn — Predictive Retention Analytics

Predicting voluntary subscriber churn from engagement behavior, and translating the model into a business case for retention spend.

> 📄 Full **Business Requirements Document**: [`docs/Netflix_Churn_BRD.docx`](docs/Netflix_Churn_BRD.docx)
> 🗺️ End-to-end **process model**: [`docs/process_model.png`](docs/process_model.png)

![Process Model](docs/process_model.png)

---

## Why this project

Most churn-analysis portfolios stop at a confusion matrix. This one goes one step further: it treats churn as a **business problem with a dollar value**, not just a classification exercise — starting from a BRD that defines objectives and a financial case, then building the pipeline that satisfies it.

## Key findings

- Churn is driven almost entirely by **engagement**, not demographics or plan type.
- Three features — `avg_watch_time_per_day`, `watch_hours`, `last_login_days` — explain **~86% of churn variance**.
- **Random Forest**: ~92% accuracy, 0.98 AUC.
- **Logistic Regression**: ~89% accuracy, 0.96 AUC (kept for coefficient interpretability).
- Because churn is predictable *before* cancellation, the business can shift from reactive win-back offers to proactive, engagement-based retention — see [Section 4 of the BRD](docs/Netflix_Churn_BRD.docx) for the illustrative revenue-protection model.

## Repo structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── data/
│   └── README.md              # where to put netflix_customer_churn.csv (not committed)
├── docs/
│   ├── Netflix_Churn_BRD.docx # business requirements document
│   ├── process_model.png      # end-to-end process diagram
│   └── data_dictionary.md
├── notebooks/
│   └── churn_eda.ipynb        # exploratory analysis (add your own run)
└── src/
    ├── data_prep.py           # load, clean, validate
    ├── feature_engineering.py # engagement features, encoding, scaling
    ├── train_model.py         # LogReg + Random Forest, cross-validation
    └── score.py                # churn-risk scoring + risk tiers
```

This mirrors the five stages in the process model: **Data → Prepare → Analyze & Model → Deploy → Act & Measure**.

## Dataset

[Kaggle — Netflix Customer Churn Dataset](https://www.kaggle.com/), 5,000 customer records: demographics, subscription details, and engagement behavior (`watch_hours`, `avg_watch_time_per_day`, `last_login_days`, etc.), with a binary `churned` label.

Download the CSV and place it at `data/netflix_customer_churn.csv` (see [`data/README.md`](data/README.md)) — raw data is gitignored, so it isn't committed to this repo.

## Getting started

```bash
git clone https://github.com/<your-username>/netflix-customer-churn.git
cd netflix-customer-churn
python -m venv .venv && source .venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Run the pipeline end to end:

```bash
python src/data_prep.py
python src/feature_engineering.py
python src/train_model.py
python src/score.py
```

Each script reads/writes CSVs under `data/processed/` so you can inspect intermediate output, and `train_model.py` prints accuracy, AUC, precision/recall, and the top feature importances for both models.

## Results

| Model | Accuracy | AUC | Notes |
|---|---|---|---|
| Random Forest | ~92% | 0.98 | Best raw performance, used for scoring |
| Logistic Regression | ~89% | 0.96 | Kept for interpretable coefficients |

## Business impact (illustrative)

Using labeled, replaceable assumptions (see BRD §4): a 15% relative reduction in churn on this 5,000-subscriber sample protects roughly **$38K/year** in recurring revenue and avoids the re-acquisition cost of ~200 subscribers/month — a number that scales linearly with subscriber base.

## Roadmap

- [ ] Swap illustrative ARPU/CAC assumptions for validated figures
- [ ] Build a risk-tier dashboard (Tableau / Power BI / Streamlit)
- [ ] A/B test retention offers against flagged high-risk accounts
- [ ] Automate monthly retraining (feedback loop in the process model)

## License

MIT — see [LICENSE](LICENSE).
