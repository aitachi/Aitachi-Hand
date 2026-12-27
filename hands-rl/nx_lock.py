"""Fresh 350 scenes after the terminal design sweep."""

import sys

from nx_eval import arm, evaluate

if __name__ == "__main__":
    i = int(sys.argv[1])
    arms = [
        arm("fb", kind="cal", hint="match"),
        arm("pi", 11, kind="cal", hint="match"),
    ] + [arm(str(s), s, kind="brake", hint="match") for s in [0, 11, 22, 33, 44, 55]]
    evaluate("lock", range(25, 32), arms[i::3], 10, 5100000)
