# ML Quiescent Galaxy Classifier

The seed-42 model classifies galaxies as quiescent (QG) or star-forming (SFG) using 18 observed colours. Only the SVM standardises its inputs. The meta-learner combines three probabilities, their pairwise products and the 18 original colours without further scaling.

Supply a CSV with the eight magnitude columns listed in `BANDS` and `z` or `zfinal` for sample selection. Training and evaluation also require a `label` column containing `QG` or `SFG`.

By default, training reads `train.csv` and `test.csv`, evaluation reads `test.csv`, and prediction reads `input.csv` from the working directory. Use `--train` and `--test` for custom training paths or `--input` for prediction and evaluation.

```bash
# Python 3.10
python -m pip install numpy==1.26.4 pandas==2.3.3 scipy==1.15.2 scikit-learn==1.7.2 xgboost==3.0.2 joblib==1.5.2
python stacking_18colors.py predict --output predictions.csv
python stacking_18colors.py evaluate --output test_predictions.csv
python stacking_18colors.py train --save-dir refit
```
