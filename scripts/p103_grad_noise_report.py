"""Cosine between half-A and half-B gradients at each size, and the implied
gradient noise scale B_noise (cos ~ 1 / (1 + B_noise / n) for independent halves)."""
import sys
from pathlib import Path
import torch
G = Path(sys.argv[1])
sizes = sorted({int(p.stem.split("_")[1]) for p in G.glob("A_*.pt")})
nA, nB = int((G / "A_n.txt").read_text()), int((G / "B_n.txt").read_text())
pairs = [(s, s) for s in sizes if s < min(nA, nB)] + [(nA, nB)]
print(f"{'decisions':>10} {'pol cos':>8} {'val cos':>8} {'full cos':>8} {'|pol|':>8} {'|val|':>8}  B_noise(pol)")
for a, b in pairs:
    A, B = torch.load(G / f"A_{a}.pt"), torch.load(G / f"B_{b}.pt")
    row = []
    for k in ("pol", "val"):
        row.append(float(torch.nn.functional.cosine_similarity(A[k], B[k], 0)))
    fa, fb = A["pol"] + A["val"], B["pol"] + B["val"]
    full = float(torch.nn.functional.cosine_similarity(fa, fb, 0))
    c = row[0]
    bn = a * (1 / c - 1) if c > 0 else float("inf")
    print(f"{a:>10} {row[0]:8.3f} {row[1]:8.3f} {full:8.3f} {float(A['pol'].norm()):8.4f} {float(A['val'].norm()):8.4f}  {bn:,.0f}")
