from cg import read
from nx_search import OUT, write

if __name__ == "__main__":
    design = {}
    for d in range(25, 32):
        for j in range(5):
            h = read(OUT / f"search_{d}_{j}.json")
            assert len(h) == 36
            if d >= 30 and j == 3:
                h += read(OUT / f"hard_{d}.json")
            design[f"{d}_{j}"] = max(h, key=lambda a: a[0])[1]
    write(OUT / "design.json", design)
