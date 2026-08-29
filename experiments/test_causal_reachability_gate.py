import unittest

from run_causal_reachability_gate import CAUSAL_EDGES, route


class CausalReachabilityTests(unittest.TestCase):
    def test_declared_edges(self) -> None:
        self.assertGreater(CAUSAL_EDGES["controlled"], 0)
        self.assertGreater(CAUSAL_EDGES["packet"], 0)
        self.assertEqual(CAUSAL_EDGES["ran"], 0)

    def test_reachable_routes_to_egate(self) -> None:
        for domain in ("controlled", "packet"):
            internal, diag = route(domain, "causal")
            self.assertEqual(internal, "egate")
            self.assertEqual(diag["causal_response_enabled"], 1)
            self.assertEqual(diag["causal_witness_violation"], 0)

    def test_unreachable_routes_to_pure_voi(self) -> None:
        internal, diag = route("ran", "causal")
        self.assertEqual(internal, "voi_only")
        self.assertEqual(diag["causal_response_enabled"], 0)
        self.assertEqual(diag["causal_abstained"], 1)
        self.assertEqual(diag["causal_witness_violation"], 0)

    def test_baselines_are_not_rewritten(self) -> None:
        for domain in CAUSAL_EDGES:
            for label in ("voi_only", "egate", "fixed", "efe", "round_robin"):
                internal, diag = route(domain, label)
                self.assertEqual(internal, label)
                self.assertEqual(diag["causal_response_enabled"], 0)


if __name__ == "__main__":
    unittest.main()
