# Evaluation results (real run, time-ordered split)

- Train rows: 34643
- Test rows: 9186
- Baseline ('always predict on-time') accuracy: 89.9%
- Model accuracy: 67.8% (-22.1 points vs. baseline)
- Model recall on 'late': 0.65
- Model precision on 'late': 0.18

## Full classification report

```
              precision    recall  f1-score   support

     on_time       0.95      0.68      0.79      8306
        late       0.18      0.65      0.28       880

    accuracy                           0.68      9186
   macro avg       0.56      0.66      0.54      9186
weighted avg       0.87      0.68      0.74      9186
```

Headline recall and precision on 'late', not bare accuracy: the baseline already clears accuracy by never predicting a delay, so accuracy alone cannot distinguish a useful model from a useless one on this data.
