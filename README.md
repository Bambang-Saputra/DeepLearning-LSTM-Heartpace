# HeartPace-LSTM

Predicting a runner's personal "normal" heart rate with an LSTM.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bambang-Saputra/DeepLearning-LSTM-Heartpace/blob/main/HeartPace_LSTM.ipynb)

Bambang Aranaya Saputra (2802388831). Deep Learning assignment, Session 04: Sequence Models (RNN and LSTM).

This is an academic project. It is not a medical tool and should not be used to judge whether a heart rate is safe.

## Contents

1. [Introduction](#1-introduction)
2. [Case description](#2-case-description)
3. [Data description](#3-data-description)
4. [Performance analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

## 1. Introduction

Most smartwatches split heart rate (HR) into training zones. The zones are usually based on a maximum HR estimated with the formula 220 minus age. The formula describes an average person. In this project's data it misses the measured maximum HR by 8.2 bpm on average, and by more than 10 bpm in 30.8% of the tests. Two people of the same age can therefore have very different normal heart rates during the same run.

This project trains an LSTM (Long Short-Term Memory network) to predict the HR that is normal for one specific person at each moment of a run. HR during exercise is sequential data. It rises with a delay when the runner speeds up, and it comes down slowly after the effort stops, so the HR at any moment depends on what happened in the previous minutes. An LSTM keeps that history in its hidden state and cell state (Hochreiter & Schmidhuber, 1997), which a feedforward network cannot do.

## 2. Case description

A runner's watch shows 172 bpm. Whether that number is normal depends on the person. A rule based on age gives the same answer to everyone born in the same year, so a runner with a naturally high HR keeps getting warnings during normal effort, and a runner with a naturally low HR gets no warning when their HR climbs far above their usual level.

The model works in two steps.

First, an LSTM reads one test as a sequence of 5-second steps. At each step it receives the treadmill speed, the time since the start, and the person's profile: age, sex, weight, height, and the average HR during the 2-minute warm-up walk. It outputs the predicted HR at every step, so the task is many-to-many regression. HR itself is not an input, because the goal is to estimate the HR that the effort should produce for that person.

Second, the difference between the real HR and the prediction shows how far someone is from their own expected HR. A point is flagged when the real HR is more than a threshold above the prediction. The threshold is the 97.5th percentile of these differences on the validation set.

The project has clear limits. The data has no clinical labels, so the model says nothing about heart safety. All tests come from a treadmill in a lab, not from outdoor running. The participants are amateur and professional athletes, so the results may not carry over to the general population.

## 3. Data description

The dataset is "Treadmill Maximal Exercise Tests from the Exercise Physiology and Human Performance Lab of the University of Malaga" (Mongin, García Romero, & Alvero Cruz, 2021), published as open access on PhysioNet under the PhysioNet Contributor Review Health Data License 1.5.0.

- Dataset page: <https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/>
- DOI: <https://doi.org/10.13026/7ezk-j442>

It contains 992 treadmill tests from 857 athletes aged 10 to 63, recorded between 2008 and 2018. Most tests start with a warm-up walk at 5 km/h. The speed then increases step by step until the athlete is exhausted, and finally drops back to 5 km/h for recovery. The data files are not stored in this repository.

| File | Content | Columns used |
|---|---|---|
| `subject-info.csv` | one row per test (992 rows) | `Age`, `Weight`, `Height`, `Sex` (1 = female), `ID`, `ID_test` |
| `test_measure.csv` | one row per breath (575,087 rows) | `time` (s), `Speed` (km/h), `HR` (bpm), `ID_test` |

Preprocessing steps:

- HR values outside 40 to 230 bpm are removed as measurement errors.
- The original rows are recorded once per breath, so the time between rows varies. Each test is resampled to one point every 5 seconds with linear interpolation.
- Tests shorter than 5 minutes are dropped and tests longer than 40 minutes are cut. All 992 tests passed these checks.
- Each test becomes a sequence of up to 480 steps with 7 features (speed, time, and the 5 profile values). Shorter tests are padded, and padding is masked out of the loss.
- The first 2 minutes are used to compute the warm-up HR, so they are not scored.
- The split is made by person, not by test: 700 tests for training, 140 for validation, and 152 for testing. The model is always evaluated on people it has never seen.

![Example test](outputs/example_test.png)

In this example the speed rises from about minute 3 to minute 14 and HR follows it with a delay. When the speed drops back to 5 km/h at minute 14, HR takes about 3 minutes to come down from 168 to about 90 bpm.

## 4. Performance analysis

### How far off is 220 minus age?

Every test was continued until exhaustion, so the highest HR in a test is the person's measured maximum.

| Metric | Value |
|---|---|
| Mean absolute error of 220 - age | 8.25 bpm |
| Tests where the formula is off by more than 10 bpm | 30.8% |

![Formula vs measured](outputs/formula_vs_measured.png)

The formula follows the general trend, but at the same age the measured maximum varies a lot. Between ages 20 and 25, for example, the points range from about 165 to above 210 bpm.

### Training

The model is one LSTM layer with 64 hidden units followed by a linear output layer. It was trained with Adam (learning rate 0.003, batch size 16) on a masked Mean Squared Error:

$$L = \frac{\sum_t m_t\left(y_t - \hat{y}_t\right)^2}{\sum_t m_t}$$

where $y_t$ is the real HR, $\hat{y}_t$ the predicted HR, and $m_t$ is 1 for scored points and 0 for padding and warm-up. Gradients are clipped to a norm of 1.0, and training stops when the validation loss has not improved for 8 epochs.

![Learning curve](outputs/learning_curve.png)

The validation loss reached its lowest value of 0.108 at epoch 27. Training stopped at epoch 35 and the weights from epoch 27 were kept. The two curves stay close together (about 0.10 for training and 0.11 for validation at the end), so the model is not overfitting much. The validation loss moves up and down between epochs, which is expected with a validation set of 140 tests.

### Prediction quality

| Metric | Value |
|---|---|
| Test MAE | 8.20 bpm |
| Test RMSE | 11.20 bpm |

![Predictions](outputs/predictions.png)

The LSTM reproduces the shape of HR during a test: the delayed rise, the peak, and the slow recovery after the speed drops. In test 100_1 the prediction follows the real HR closely during the run. The errors come mostly from the level of HR for particular people. In test 439_1 the person's HR rose much faster than expected (about 185 bpm against a predicted 157 bpm at minute 3.5), and in test 99_54 the prediction is 15 to 20 bpm too high for most of the run. Errors like these explain why RMSE is noticeably higher than MAE. The age, body size, and warm-up HR do not fully capture how strongly a person's heart reacts to effort.

The 8.20 bpm of the LSTM and the 8.25 bpm of the formula should not be compared directly. The formula estimates one number per person (the maximum), while the LSTM predicts the full HR curve at every 5-second step.

### Personal limit vs age-based rule

| Metric | Value |
|---|---|
| Personal threshold | 22.2 bpm above the predicted HR |
| Points flagged by the age rule, HR above 90% of (220 - age) | 22.2% |
| Points flagged by the personal rule | 2.2% |

![Personal flag](outputs/personal_flag.png)

In test 756_1 the real HR stays close to or below the HR the LSTM expects, so the personal rule flags nothing. The age rule flags the stretch between about minute 18 and 21.5, where HR passes about 149 bpm. Every test in the dataset is an ordinary maximal test, so most of the 22.2% of points flagged by the age rule are false alarms.

The personal threshold is wide. Because some people are predicted 15 to 20 bpm off, the threshold had to be 22.2 bpm, and a smaller deviation would go unnoticed. A model that predicts each person's HR level more accurately would allow a tighter limit. Two directions that could help are a lower learning rate and an extra input for the change in speed between steps; neither has been tested here.

## 5. Coding

All code is in `HeartPace_LSTM.ipynb` and runs in Google Colab with PyTorch.

To run it:

1. Download `subject-info.csv` and `test_measure.csv` from the dataset page and put them in Google Drive under `MyDrive/DeepLearning/`.
2. Open the notebook in Colab with the badge above. A GPU runtime is faster, but a CPU runtime also works.
3. Choose `Runtime > Run all` and allow Colab to access Google Drive. Results are written to `MyDrive/DeepLearning/outputs/`.

The results in this README come from a run with `SEED = 123`. A different seed gives a different split and slightly different numbers.

| Notebook section | What it does |
|---|---|
| 1. Setup | imports, Google Drive mount, seed |
| 2. Load the data | reads the two CSV files |
| 3. Clean and resample | removes invalid HR, resamples to 5-second steps |
| 4. Explore the data | checks the 220 - age formula, plots one test |
| 5. Features and split | builds the inputs and splits by person |
| 6. LSTM model | defines the model and the masked loss |
| 7. Training | Adam, gradient clipping, early stopping |
| 8. Evaluation | MAE, RMSE, prediction plots |
| 9. Flagging unusual HR | personal threshold compared with the age rule |
| 10. Summary | saves the results table |

The model:

```python
class HRLSTM(nn.Module):
    def __init__(self, n_features=7, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h).squeeze(-1)
```

The loss ignores padded steps and the warm-up:

```python
def masked_mse(pred, y, m):
    return ((pred - y) ** 2 * m).sum() / m.sum()
```

Repository layout:

```
DeepLearning-LSTM-Heartpace/
├── HeartPace_LSTM.ipynb   notebook with code, outputs, and interpretation
├── README.md
├── requirements.txt       packages for running outside Colab
└── outputs/               figures and summary.csv from the reported run
```

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780. <https://doi.org/10.1162/neco.1997.9.8.1735>
- Mongin, D., García Romero, J., & Alvero Cruz, J. R. (2021). Treadmill Maximal Exercise Tests from the Exercise Physiology and Human Performance Lab of the University of Malaga (version 1.0.1). PhysioNet. <https://doi.org/10.13026/7ezk-j442>
- Mongin, D., Chabert, C., Courvoisier, D. S., García-Romero, J., & Alvero-Cruz, J. R. (2021). Heart rate recovery to assess fitness: Comparison of different calculation methods in a large cross-sectional study. *Research in Sports Medicine*. <https://doi.org/10.1080/15438627.2021.1954513>
- Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. <https://doi.org/10.1038/s44360-026-00096-z>
