# Age intervals and the modularity of affine attachment graphs

Zenodo: [doi:10.5281/zenodo.25566504](https://doi.org/10.5281/zenodo.25566504) (all versions).

Yitzchak Shmalo

In an affine preferential attachment graph with h edges per vertex, the modularity tends, as the number of
vertices and then h grow, to the value mu_delta of a variational problem over the partitions of [0,1]. The point t
stands for the age of a vertex. The paper proves that the problem has a solution and that every solution consists
of finitely many intervals. With interval arithmetic it proves that there are always exactly three intervals:
[0,x], (x,y], (y,1]. For uniform attachment mu is 0.144528..., with x = 0.153246... and y = 0.328362...

## Contents

- `paper.tex`, [`paper.pdf`](paper.pdf): the paper.
- `code/core.py`: interval arithmetic with outward rounding, and the tables of the function q.
- `code/countB.py`: at most four intervals.
- `code/patterns.py`: excludes the sequences 0101, 0102, 0121 and 0123.
- `code/gap.py`: two intervals are never optimal.
- `code/uniq.py`: uniqueness of x and y for delta >= 0.45.
- `code/mu.py`: uniqueness for the seven values of delta in Table 1, and the values in the table.
- `code/output/`: the output of these programs.

## Running the programs

Python 3 and numpy are needed.

```
cd code
python countB.py 256
python patterns.py all 256
python gap.py 256
python uniq.py 40 256
python mu.py
```

The first program that runs builds a table, which takes several minutes, and stores it as `tab256.npz`. A stored table is used only if it was
built by the same version of `core.py`. Once the table exists, the longest run is `uniq.py`, about seven minutes on a laptop. It covers the
rows 40 to 255 of gamma = i/512. The rows 40 to 46 fail, and the rows from 47 on, which contain all delta >= 0.45, pass.

In the programs g is gamma, s is the square root of t, phi is the function varphi of the paper, and h is the function
called chi there.
