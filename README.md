# IVF outcome model

Training code and a Flask interface for estimating the chance of ultrasound-confirmed pregnancy after IVF.

**Author:** Toghrul Mammadov

This is a research prototype from an MSc dissertation at Robert Gordon University (awarded 2025, grade A). It is not a medical device and must not be used to make clinical decisions.

## What is not in this repository

Clinic records are not included. The fitted model files are not included either: they were trained on records from IRM Medical Center (Almaty) that are not released. Do not add those files to this repository.

The training scripts expect a local CSV that is not published here. They will not run without it.

## Reported result

An earlier protocol fit preprocessing on the full table and looked stronger than it was. The result to cite is the later locked stratified holdout (3,549 training rows / 888 test rows), with preprocessing fit on the training rows only:

- Model: XGBoost with `scale_pos_weight`
- ROC-AUC 0.81
- F1 0.71
- Recall 0.73
- Precision 0.68
- Accuracy 0.75
- Majority-class accuracy on the same test rows: 0.59

A conference abstract from the XVII KARM Congress (Almaty, 7–8 November 2025) describes the earlier model and an accuracy of 92%. That figure is not the locked-holdout result.

## Run the interface

```bash
pip install -r requirements.txt
python run_app.py
```

Open http://localhost:5000

Without a model file in `models/`, the interface starts but cannot score a case. Batch upload accepts a CSV supplied by the user at runtime. Nothing uploaded through the form is stored in this repository.

## Licence

MIT. See [LICENSE](LICENSE).
