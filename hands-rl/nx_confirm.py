import sys

from nx_eval import arm, evaluate


def c(name, s=0, lag=20, kind="robust", hint="match"):
    return arm(name, s, lag, kind, hint)


if __name__ == "__main__":
    i = int(sys.argv[1])
    blocks = [
        [c("fb"), c("11", 11), c("22", 22), c("33", 33), c("44", 44), c("55", 55)],
        [
            c("old", kind="cal", hint="estimate"),
            c("match", kind="cal"),
            c("single", hint="single"),
            c("oracle", hint="oracle"),
            c("grid", kind="grid"),
        ],
        [
            c("lag", lag=100),
            c("predict", lag=100, hint="predict"),
            c("predict11", 11, 100, hint="predict"),
            arm("fixed", kind="robust", hint="match", mode="fixed"),
        ],
        [c(str(s), s, kind="unseen") for s in [0, 11, 22, 33, 44, 55]],
    ]
    evaluate(
        "final" if i != 3 else "unseen",
        [25, 27, 29, 31] if i == 3 else range(25, 32),
        blocks[i],
        10,
        2800000,
    )
