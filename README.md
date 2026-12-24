# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link

## How to run my solution

The two large input files are not included in this repository. Place `train_test.csv` and `validation.csv` in the `data/` folder, then run (Windows):

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

| File | Purpose |
|---|---|
| `explore.py` | Data exploration |
| `clean.py` | Cleaning functions |
| `baseline.py` | Simple distance-based baseline |
| `experiment.py` | Feature comparison |
| `month_check.py` | Checks whether `quote_signal` is stable across months |
| `train.py` | Time-based validation (train Jan-Aug, test Sep-Oct) |
| `predict.py` | Final predictions, trained on all Jan-Oct data |
