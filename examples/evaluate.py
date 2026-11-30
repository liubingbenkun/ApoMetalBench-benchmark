"""Exercise coordinate and residue matching on two illustrative sites."""
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/3_evaluation"))
from evaluation import assign_pairs, score_candidate_pairs


def example_sites():
    rows = []
    for name, offset, positions in [("A", 0, [10, 11]), ("B", 4, [20, 21])]:
        points = [[offset, 0, 0], [offset + 1, 0, 0]]
        atoms = dict(zip(positions, [[point] for point in points], strict=True))
        rows.append({
            "site_id": name, "canonical_donor_signature": ";".join(map(str, positions)),
            "neighborhood_status": "ok", "hull_vertices_json": json.dumps(points),
            "site_residue_positions_json": json.dumps(positions),
            "direct_donor_positions_json": json.dumps(positions),
            "residue_atom_coordinates_json": json.dumps(atoms),
        })
    return pd.DataFrame(rows)


def main():
    keys = dict(model_id="example", run_id="demo", input_id="illustrative-chain", state="apo")
    sites = example_sites().assign(**keys)
    # This point is within 3 Å of both hulls. A single prediction can recover only one site.
    coordinates = pd.DataFrame([dict(prediction_id="p1", rank=1, output_type="coordinate",
                                      coordinate_x=2.0, coordinate_y=0.0, coordinate_z=0.0)])
    residues = pd.DataFrame([dict(prediction_id="p2", rank=1, output_type="residue_set",
                                  predicted_residue_positions_json="[20,21]")])
    for frame, mode, expected in [(coordinates, "neighborhood", "A"), (residues, "residue", "B")]:
        pairs = score_candidate_pairs(frame.assign(**keys), sites, {"candidate_radius_A": 3.0})
        hits = assign_pairs(pairs, mode, cutoff_rank=5, require_success=True)
        assert set(hits) == {expected}
        print(f"{mode}: retrieved site {expected} (1 of 2 sites)")


if __name__ == "__main__":
    main()
