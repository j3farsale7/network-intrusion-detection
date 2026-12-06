# Results

Model: random forest with 100 trees, trained on 125973 flows (122 features).

## Headline (attack vs normal, threshold 0.5)

| Test set | Flows | Accuracy | Detection rate | False alarm rate | Precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| 20% hold-out of KDDTrain+ | 25195 | 99.90% | 99.83% | 0.03% | 99.97% | 0.9999 |
| KDDTest+ | 22544 | 78.61% | 64.47% | 2.71% | 96.92% | 0.9587 |
| KDDTest-21 (hard subset) | 11850 | 59.32% | 52.99% | 12.17% | 95.15% | 0.8156 |

## Five-class results on KDDTest+

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| normal | 9711 | 66.56% | 97.33% | 79.06% |
| dos | 7458 | 96.42% | 82.98% | 89.20% |
| probe | 2421 | 85.90% | 61.92% | 71.96% |
| r2l | 2754 | 97.70% | 6.17% | 11.61% |
| u2r | 200 | 66.67% | 2.00% | 3.88% |
| macro average | | 82.65% | 50.08% | 51.14% |

Five-class accuracy: 76.80%.

Confusion matrix (rows are the true class, columns the predicted class):

| true / predicted | normal | dos | probe | r2l | u2r |
|---|---:|---:|---:|---:|---:|
| normal | 9452 | 67 | 192 | 0 | 0 |
| dos | 1218 | 6189 | 51 | 0 | 0 |
| probe | 759 | 163 | 1499 | 0 | 0 |
| r2l | 2580 | 0 | 2 | 170 | 2 |
| u2r | 191 | 0 | 1 | 4 | 4 |

## Known versus novel attack types (KDDTest+)

| Attack group | Flows | Detected |
|---|---:|---:|
| Types also present in training | 9083 | 77.17% |
| Types never seen in training | 3750 | 33.73% |

Novel types: apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint, sendmail, snmpgetattack, snmpguess, sqlattack, udpstorm, worm, xlock, xsnoop, xterm.

## Alert threshold trade-off (KDDTest+)

| Threshold | Detection rate | False alarm rate | Precision | Accuracy |
|---:|---:|---:|---:|---:|
| 0.50 | 64.47% | 2.71% | 96.92% | 78.61% |
| 0.40 | 67.77% | 2.87% | 96.89% | 80.42% |
| 0.30 | 74.27% | 3.33% | 96.72% | 83.92% |
| 0.20 | 78.31% | 7.54% | 93.21% | 84.41% |
| 0.10 | 87.17% | 9.32% | 92.52% | 88.68% |
| 0.05 | 91.68% | 10.17% | 92.25% | 90.88% |

## Comparison with scikit-learn (KDDTest+)

| Model | Fit time | Predict time per flow | Accuracy | Macro F1 | Detection rate | False alarm rate | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision tree (this project) | 26.2 s | 0.7 us | 76.53% | 52.76% | 63.75% | 2.79% | 0.8048 |
| Decision tree (scikit-learn) | 1.8 s | 0.3 us | 75.91% | 51.96% | 63.24% | 3.64% | 0.7980 |
| Random forest, 100 trees (this project) | 88.6 s | 54.7 us | 76.80% | 51.14% | 64.47% | 2.71% | 0.9587 |
| Random forest, 100 trees (scikit-learn) | 3.2 s | 3.4 us | 74.13% | 49.14% | 62.12% | 2.68% | 0.9562 |

Inference cost of the saved model: 55.2 us per flow (batch of the whole test set).
