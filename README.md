# ComorbidNet

Predicting four diseases that tend to occur together (type 2 diabetes, hypertension, metabolic syndrome, chronic kidney disease) from 13 shared biomarkers, and testing whether modelling them jointly actually helps.

**The answer here is no.** A classifier chain, which passes each disease prediction on to the next model, performs the same as four independent models.

![Chain AUC minus independent AUC over 20 splits, centred on zero for all four diseases](results/auc_difference.png)

| Disease | Independent AUC | Chain AUC | Difference (SD) |
|---|---:|---:|---:|
| Type 2 diabetes | 0.905 | 0.905 | 0.0000 (0.0000) |
| Hypertension | 0.771 | 0.771 | -0.0002 (0.0019) |
| Metabolic syndrome | 0.922 | 0.922 | -0.0002 (0.0013) |
| Chronic kidney disease | 0.851 | 0.851 | +0.0002 (0.0026) |

Averages over 20 random train/test splits, with identical XGBoost settings for both approaches. Diabetes is identical by construction, since it is the first link in the chain. Hamming loss is 0.165 independent and 0.164 chain. Raw output: [`results/evaluation.json`](results/evaluation.json).

An earlier version of this README reported a gain of about 0.03 AUC. That did not reproduce and has been removed.

## Why the chain has nothing to add

The diseases are correlated, but mostly through the biomarkers they share, and both approaches already see those biomarkers. Once the inputs are known, the other labels carry little extra information.

## Data

2,000 **synthetic** patients from [`generate_data.py`](generate_data.py), driven by three hidden factors: insulin resistance, vascular stress and obesity. This is a study of a modelling idea, not evidence about real patients.

## Run it

```bash
git clone https://github.com/Hridambiswas/comorbidnet.git
cd comorbidnet
pip install -r requirements.txt
python evaluate.py   # the comparison above
python main.py       # one split, with collinearity checks and SHAP
```

The tests need `pip install pytest`, then `pytest`. They run the comparison again and check it against the numbers above.

## License

[MIT](LICENSE)
