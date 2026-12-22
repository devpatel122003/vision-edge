# Design note: the threshold is frozen from normal images only

## The choice

Every detector produces a score; the decision "flag for review" needs a
threshold. VisionEdge picks it once, at fit time, from a held-out set of
**normal** calibration images, stores it in the bundle, and never touches it
again during evaluation. The calibration function takes a list of normal
scores and nothing else (`visionedge/calibration.py`), so test labels cannot
reach it, and a test (`test_relabelling_test_images_cannot_move_threshold`)
swaps every test label to prove it.

The default rule is a conformal order statistic: with `n` calibration scores
and a target false rejection rate `alpha`, use the `k`-th smallest score with
`k = ceil((n + 1)(1 - alpha))`. If normal scores are exchangeable, a new normal
image exceeds it with probability at most `alpha`. When `n` is too small for
the target (fewer than 19 images for 5%), the code says so in the bundle and
in the output instead of silently pretending.

## Why it matters most

It decides what the headline numbers mean. The original experiment used the
95th percentile of **six** calibration scores. With six values that
percentile sits between the 5th and 6th smallest, so a new good part is
expected to be rejected 14% to 29% of the time, not 5%. The calibration study
(`benchmarks/*-calibration`) measures this directly: resampling six-image
calibration sets moves the learned detectors' false rejection rate across a
wide range on the same test set, while 40 images pin it down. The "pixel
baseline flagged one normal image, the patch detector two" comparison from v1
is inside that noise.

It also explains most of the distribution-shift results. Under a 4 px shift
the PatchCore ranking is still perfect (AUROC 1.0) but every good part lands
above the frozen threshold. That is a calibration failure, not a feature
failure, and it is visible only because the threshold is not re-tuned on test
data.

## Strongest rejected alternative

Choose the threshold that maximises F1 (or Youden's J) on the labelled test
set. Many anomaly-detection papers report this, and it would make every
detector here look better. It was rejected because it uses the answers to set
the question: the reported precision and recall would describe a threshold no
one could have chosen before seeing the defects, and it would hide exactly the
calibration fragility the shift study exposes. Threshold-free AUROC is
reported alongside, so ranking quality is still visible without that leak.
