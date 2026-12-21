"""B: shared-weights parity of cafe_plus against the pinned upstream CAFE_Net.

Run from the repository root:

    python -B experiments/B_model_tests/verify_parity.py

Loads upstream weights into models.cafe.CAFEPlusNet (strict key match after
removing the adapter's "network." prefix) and requires bit-identical outputs.
Exits non-zero on any mismatch so it can be used in CI or a pre-merge check.
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cafe_adapter import OfficialCafeAdapter  # noqa: E402
from models.cafe import CAFEPlusNet  # noqa: E402

CASES = (
    dict(label="1d-minimal", input_dim=1, output_dim=1, rff_mapping_size=3, rff_scale=30.0,
         cheb_order=2, num_branches=3, hidden_features=6, hidden_layers=1, tol=0.0),
    dict(label="2d-auto-width", input_dim=2, output_dim=3, rff_mapping_size=6, rff_scale=30.0,
         cheb_order=4, num_branches=3, hidden_features=0, hidden_layers=1, tol=0.0),
    dict(label="cheb-order-1+single-branch", input_dim=2, output_dim=3, rff_mapping_size=5,
         rff_scale=12.5, cheb_order=1, num_branches=1, hidden_features=9, hidden_layers=0,
         tol=0.0),
    dict(label="two-branches", input_dim=2, output_dim=3, rff_mapping_size=5, rff_scale=30.0,
         cheb_order=3, num_branches=2, hidden_features=7, hidden_layers=2, tol=0.0),
    dict(label="deep-3", input_dim=1, output_dim=2, rff_mapping_size=4, rff_scale=45.0,
         cheb_order=6, num_branches=4, hidden_features=11, hidden_layers=3, tol=0.0),
    dict(label="yaml-default-88-30", input_dim=2, output_dim=3, rff_mapping_size=88,
         rff_scale=30.0, cheb_order=30, num_branches=3, hidden_features=236,
         hidden_layers=1, tol=0.0),
)


def coordinates(input_dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(64, input_dim, generator=generator) * 2 - 1


def check(case: dict, seed: int) -> float:
    kwargs = {k: v for k, v in case.items() if k not in ("label", "tol")}
    torch.manual_seed(seed)
    mine = CAFEPlusNet(**kwargs)
    official = OfficialCafeAdapter(**kwargs)
    state = {key[len("network."):]: value for key, value in official.state_dict().items()}
    mine.load_state_dict(state)  # strict: any key drift must fail here
    coords = coordinates(case["input_dim"], seed)
    with torch.no_grad():
        difference = (mine(coords) - official(coords)).abs().max().item()
    return difference


def main() -> int:
    failures = 0
    print(f"{'case':30s} {'seed':>4s} {'max|abs|':>10s}")
    for case in CASES:
        for seed in (0, 1, 7):
            difference = check(case, seed)
            ok = difference <= case["tol"]
            failures += 0 if ok else 1
            print(f"{case['label']:30s} {seed:4d} {difference:10.3e}"
                  f"{'' if ok else '   MISMATCH'}")
    print("\nPASS: every case is bit-identical to upstream" if not failures
          else f"\nFAIL: {failures} case(s) differ")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
