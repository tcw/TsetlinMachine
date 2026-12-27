"""The noisy XOR demo from the main folder: learn it from data where many training answers are wrong."""
import time
from pathlib import Path

import numpy as np

from tsetlin import TsetlinMachine

here = Path(__file__).resolve().parent.parent
train = np.loadtxt(here / "NoisyXORTrainingData.txt", dtype=np.uint8)
test = np.loadtxt(here / "NoisyXORTestData.txt", dtype=np.uint8)
started = time.perf_counter()
tm = TsetlinMachine(train.shape[1] - 1, 2, clauses=20, T=15, s=3.9, weighted=False).fit(train[:, :-1], train[:, -1], epochs=200)
seconds = time.perf_counter() - started
print(f"{(tm.predict(test[:, :-1]) == test[:, -1]).mean():.1%} right on the test data, {seconds:.2f} s of training")
for weight, answer, rule in tm.rules(top=6):
    print(f"{'for' if weight > 0 else 'against'} {answer}, weight {abs(weight)}: {rule}")
