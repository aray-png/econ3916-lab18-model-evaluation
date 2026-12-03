# Abigail Ray || ECON 3916 || Model Evaluation: The Curve, and What It Cannot Tell You

**ECON 3916: Applied Machine Learning for Economists, Lab 18**

## Objective
I evaluated two classifiers on a rare outcome and showed that summary scores like AUC can't choose a model or a threshold unless I also know what each kind of error costs.

## Methodology
- Simulated 8,000 cases of a rare outcome with five features, one of them pure noise. I split them 70/30 into training and test rows, stratified so both sets had the same share of positives: 11.8% of the test rows (283 of 2,400) were positive.
- Fit a scaled logistic regression on the training rows and drew its ROC curve and precision-recall curve on the test rows.
- Fit a second model, a gradient-boosted classifier (120 trees, depth 2). I compared the two models on ROC AUC, average precision, and precision at four recall levels.
- Ran a paired bootstrap with 500 resamples of the test set. Each resample scored both models on the same rows, which gave a 95% interval for the gap between them.
- Built an expected-cost curve where a missed positive costs ten times a false alarm. I chose the cheapest threshold using cross-validated probabilities on the training rows, then priced it on the test rows once.
- Swept the cost ratio from 2:1 to 50:1 for both models, choosing each threshold the same way, to see whether the cheaper model changes.
- Wrote `roc_point()`, a function that returns the false positive rate and true positive rate at any threshold, and checked it against scikit-learn's ROC curve.

## Key Findings
- **The two curves tell different stories.** The logistic model had a ROC AUC of 0.847 but an average precision of only 0.465. With few positives, a lot of false alarms barely move the false positive rate, but they pull precision down hard.
- **I can't separate the two models.** The boosted model's ROC AUC was 0.8431. The logistic model's AUC lead was +0.0038 on the full test set, but the bootstrap's 95% interval was [-0.0020, +0.0094], which includes zero. At recall 0.6 the boosted model led on precision by 0.0181, but that interval, [-0.0473, +0.0254], also includes zero. The ranking that seems to flip between recall levels could just be chance.
- **The threshold matters more than the model.** With a 10:1 cost ratio, the threshold I chose on the training rows was 0.0905. On the test rows it cost 0.4692 per case, about half the 0.9437 at the default 0.5. It was close to the closed-form threshold of 0.0909, which cost 0.4683. The cost curve is flat near its minimum, so a rough cost ratio is good enough.
- **Which model is cheaper depends on the cost ratio, and the gaps are small.** The logistic model was cheaper at 2:1, 10:1, 20:1, 30:1 and 50:1, and the boosted model was cheaper at 5:1. Every gap was small enough that I wouldn't act on it.
- **My operating point.** At my chosen threshold of 0.0905, `roc_point()` gave a false positive rate of 0.296 and a true positive rate of 0.823.
- **What the curve can't tell me.** To choose a model and a threshold I need the cost of each kind of error. That comes from the business, not from the data. With no clear difference in score, I would pick the logistic model because its coefficients are easier to explain and maintain.
