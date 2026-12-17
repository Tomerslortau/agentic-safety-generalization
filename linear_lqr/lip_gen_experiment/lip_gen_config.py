"""Configuration of the ratio-vs-generalization experiment (Appendix L.3).

Four bins, one (||A||_2, ||B||_2) setting each, the same for every dimension m, with three
systems (seeds) per bin. The (0.5, 0.5) bin uses the seeds of the imitation systems
(imitation_config.SEEDS), so its systems are those of Appendix L.2. Students are trained
with the settings of imitation_config.py for the system's m.

    python lip_gen_config.py spec <file>    # one line "m A B seed" per system, for candidates.py
"""

import sys

DIMS = (10, 15, 20)
SYSTEMS_PER_N2 = 800          # tasks per system: 800 m^2

# (||A||_2, ||B||_2) -> seeds, per m
SYSTEMS = {
    10: {(0.8, 1.0): (3000, 3001, 3002), (0.5, 0.5): (14, 48, 99),
         (0.2, 0.25): (3003, 3004, 3005), (0.1, 0.1): (3006, 3007, 3008)},
    15: {(0.8, 1.0): (3009, 3010, 3011), (0.5, 0.5): (14, 48, 99),
         (0.2, 0.25): (3012, 3013, 3014), (0.1, 0.1): (3015, 3016, 3017)},
    20: {(0.8, 1.0): (3018, 3019, 3020), (0.5, 0.5): (14, 48, 99),
         (0.2, 0.25): (3021, 3022, 3023), (0.1, 0.1): (3024, 3025, 3026)},
}


def spec_lines():
    return [f"{m} {a:g} {b:g} {s}" for m in DIMS for (a, b), seeds in SYSTEMS[m].items() for s in seeds]


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        with open(sys.argv[2], "w") as f:
            f.write("# m A B seed\n" + "\n".join(spec_lines()) + "\n")
        print(f"wrote {len(spec_lines())} systems to {sys.argv[2]}")
