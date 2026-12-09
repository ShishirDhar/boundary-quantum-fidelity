We aren't sure. Nothing in the pipeline tests whether 384 numbers are enough, and the evidence we have points the other way.

- **PCA's 99% figure doesn't answer it.** Keeping 99% of the variance means the 256 numbers preserve most of the spread of the photos. The disease label might live in the 1% that was dropped, or in the directions with the least variance. Variance and class information are different things.
- **The 384 numbers are generic.** DINOv2 was trained on general images, not dermoscopy. Lesion features such as pigment network, border irregularity and colour asymmetry may be weakly encoded, especially after resizing to 224×224. The resolution audit exists because of this concern, and its result hasn't been reviewed yet.
- **The results suggest the representation is weak.** Known own-class scores (median about 0.07–0.09) sit almost on top of unknown scores (median about 0.08). Dev F1 is about 0.35 and barely moves from the untrained model. That could mean the features don't separate the classes, or that the 48-parameter scorer can't use them. Our current results can't tell those apart.
- **The check we planned was skipped.** Task 3 deferred the 384-vs-256 comparison to Task 5, and Task 5 only ran the classical scorer, so that comparison never happened.

A direct test would settle it. Train a simple linear classifier (logistic regression) on the raw 384 features, using the same fold splits, and compare its dev macro-F1 with the 0.35 we have now:

- If the linear classifier also stays near 0.35, the representation is the bottleneck. The 384 numbers don't carry enough class information, and the quantum model can't fix that.
- If it scores much higher, the features are fine and the 48-parameter scorer is the bottleneck.

Should I run that linear probe on the existing features? It uses only the files already in `data/processed/`, and it shouldn't change any outputs.