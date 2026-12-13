"""Follow-up controls for compact products, changing inputs and inference shapes."""
from geometry import pick
from pairs import RIVALS
from balanced import RANK

CONTROLS = ("vectors", "compact", "large", "rotating", "device", "server")


def vectors():
    # Four widths, three bands of A sizes and eight draws per band.
    # Alternate full reduction tiles with independent clipped edges.
    for n in range(1, 5):
        used = set()
        for low, high in ((2**12, 2**17), (2**17, 2**21), (2**21, 2**25)):
            draw = pick(f"{n}-{low}", "narrow-matrices-1")
            for clipped in (False, True) * 4:
                while True:
                    m = 16 * draw(2, min(640, high // (64 * 16)))
                    if clipped:
                        m -= draw(1, 15)
                    a = max(1, (low // m + 64) // 64)
                    b = min(128, high // (64 * m))
                    if a > b:
                        continue
                    k = 64 * draw(a, b)
                    if clipped:
                        k -= draw(1, 63)
                    if k >= 64 and low < m * k <= high and (m, k) not in used:
                        used.add((m, k))
                        yield f"n{n} {m} {n} {k}"
                        break


def setup(name):
    if name not in CONTROLS:
        raise ValueError(f"Unknown control {name}")
    shapes = (list(vectors()) if name == "vectors" else
              (RANK / f"{name}.txt").read_text().splitlines())
    rivals = tuple(RIVALS)
    if name == "large":
        rivals = ("maxmul", "mp", "apple", "eigen", "elastic", "openblas")
    work = 100_000_000 if name in ("device", "server", "vectors") else 4_000_000_000
    return shapes, ("cob", "base", *rivals), work
