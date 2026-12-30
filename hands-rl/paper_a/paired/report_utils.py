import numpy as np, itertools
from scipy.stats import t


def paired(diff):
    n = len(diff)
    h = diff.std(ddof=1) * t.ppf(0.975, n - 1) / n**0.5
    sign = np.array(list(itertools.product([-1, 1], repeat=n)))
    p = np.mean(abs(sign @ diff / n) >= abs(diff.mean()) - 1e-10)
    return dict(
        mean=diff.mean(),
        lo=diff.mean() - h,
        hi=diff.mean() + h,
        p=p,
        wins=sum(diff > 0),
    )
