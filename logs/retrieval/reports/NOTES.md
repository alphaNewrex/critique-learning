Accuracy reports for the decision models. Written by `python -m retrieval.train <laya|bert> cv 20 flip`, which combines the five Val slices in `../scores` so every one of the 250 training questions is scored once.

Each report lists, per epoch, accuracy and mean P(correct) for: no memory, a random critique, the model's pick (from all critiques and from stella's top 10), stella's top critique, and the best possible pick. "vs stella" counts the questions only the model got right and only stella got right.

We report epoch 3, decided before seeing the results.
