Decision-model scores: one number per (question, critique) row, for each training epoch. Higher means the model thinks the critique is more likely to help. Written by `python -m retrieval.train <laya|bert> <slice|test> 20 flip`.

Training setup: the target is min(P(correct), P(correct with the two games swapped)); the input is the question with its genres plus one critique with its genres and stella rank and distance; 3 epochs.

- `<model>_flip_n20_fold<0-4>.json`: scores for the 50 Val questions of that slice, after training on the other 200. Rows are in the order of `pairs.load(<slice>)["val"]`.
- `<model>_flip_n20_foldtest.json`: scores for the 250 test questions (25 critiques each), after training on all 250 training questions. Rows are in the order of `pairs.load("test")["val"]`.
