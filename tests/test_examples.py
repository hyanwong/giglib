import numpy as np
import pytest

import giglib
import giglib.examples as examples
from giglib.tools import annotations

# The copy number of each gene in each structure, from its name (HxAyBz: x copies of AMY1, y
# of AMY2A and z of AMY2B, with Ay and Bz left out when 1)
STRUCTURES = {
    "H1a": {"AMY1": 1, "AMY2A": 1, "AMY2B": 1},
    "H2A0": {"AMY1": 2, "AMY2A": 0, "AMY2B": 1},
    "H3r": {"AMY1": 3, "AMY2A": 1, "AMY2B": 1},
    "H4A2": {"AMY1": 4, "AMY2A": 2, "AMY2B": 1},
    "H5": {"AMY1": 5, "AMY2A": 1, "AMY2B": 1},
    "H7": {"AMY1": 7, "AMY2A": 1, "AMY2B": 1},
    "H9": {"AMY1": 9, "AMY2A": 1, "AMY2B": 1},
    "H2A2B2": {"AMY1": 2, "AMY2A": 2, "AMY2B": 2},
    "H3A3B3": {"AMY1": 3, "AMY2A": 3, "AMY2B": 3},
    "H4A2B2": {"AMY1": 4, "AMY2A": 2, "AMY2B": 2},
}

# The gene copies of each structure, in order along it, as in Fig. 2c of the paper: 1, 2A and
# 2B for AMY1, AMY2A and AMY2B, "p" for a partial copy (the pseudogene AMY2Ap), and "<" for a
# reversed copy
ARRANGEMENTS = {
    "H1a": "2B 2A 1",
    "H2A0": "2B 1< 2Ap< 1",
    "H3r": "2B 2A 1 1< 2Ap< 1",
    "H4A2": "2B 2A 1 2A 1 1< 2Ap< 1",
    "H5": "2B 2A 1 1< 2Ap< 1 1< 2Ap< 1",
    "H7": "2B 2A 1 1< 2Ap< 1 1< 2Ap< 1 1< 2Ap< 1",
    "H9": "2B 2A 1 1< 2Ap< 1 1< 2Ap< 1 1< 2Ap< 1 1< 2Ap< 1",
    "H2A2B2": "2B 2A 1 2B 2A 1",
    "H3A3B3": "2B 2A 1 2B 2A 1 2B 2A 1",
    "H4A2B2": "2B 2A 1 2B 2A 1 1< 2Ap 1",
}


class TestAmylase:
    @pytest.fixture(scope="class")
    @classmethod
    def gig(cls):
        return examples.amylase()

    def whole_copies(self, gig, u):
        """The number of whole copies of each gene in genome u"""
        genes = annotations.anchored(gig, "genes")
        found = annotations.descent(gig, genes, nodes=[u])[u]
        return {
            gene.info["name"]: sum(
                piece.segment.right - piece.segment.left == gene.right - gene.left for piece in pieces
            )
            for gene, pieces in zip(genes, found)
        }

    def test_arrangements(self, gig):
        genes = annotations.anchored(gig, "genes")
        samples = [int(u) for u in gig.sample_nodes(time=0).ids]
        found = annotations.descent(gig, genes, nodes=samples)
        for u in samples:
            copies = []
            for gene, pieces in zip(genes, found[u]):
                for piece in pieces:
                    label = gene.info["name"].removeprefix("AMY")
                    if piece.segment.right - piece.segment.left < gene.right - gene.left:
                        label += "p"
                    if piece.to_node.sign < 0:
                        label += "<"
                    copies.append((piece.segment.left, label))
            structure = gig.nodes[u].metadata["structure"]
            assert " ".join(label for _, label in sorted(copies)) == ARRANGEMENTS[structure]

    def test_valid(self, gig):
        # (a Graph is a validated view of its tables, so building it is the check)
        assert isinstance(gig, giglib.Graph)
        assert len(gig.sample_nodes(time=0).ids) == len(STRUCTURES) + 1  # (H5 is sampled twice)

    def test_ancestral_genome(self, gig):
        (ancestral,) = np.flatnonzero(np.isinf(gig.tables.nodes.time)).tolist()
        assert gig.nodes[ancestral].metadata["structure"] == "H1a"
        # Its units run end to end, in order, and the genes are inside them
        units = gig.nodes[ancestral].metadata["amylase_units"]
        assert [u["left"] for u in units[1:]] == [u["right"] for u in units[:-1]]
        assert units[0]["left"] == 0
        assert units[-1]["right"] == gig.sequence_length(ancestral)
        for gene in gig.nodes[ancestral].metadata["genes"]:
            assert any(u["left"] <= gene["left"] < gene["right"] <= u["right"] for u in units)

    def test_copy_numbers_match_the_names(self, gig):
        found = set()
        for u in gig.sample_nodes(time=0).ids:
            structure = gig.nodes[u].metadata["structure"]
            assert self.whole_copies(gig, int(u)) == STRUCTURES[structure]
            found.add(structure)
        assert found == set(STRUCTURES)

    def test_a_structure_arises_twice(self, gig):
        # Most structures arose recurrently in the paper; here H5 has two origins: two genomes
        # with H5 whose parent has another structure
        def structure(u):
            return gig.nodes[u].metadata.get("structure")

        origins = [
            u
            for u in range(len(gig.nodes))
            if structure(u) == "H5" and structure(gig.iedges_for_child(u)[0].parent) != "H5"
        ]
        assert len(origins) == 2

    def test_the_neanderthal_is_ancestral(self, gig):
        (archaic,) = (u for u in gig.sample_nodes().ids if gig.nodes[u].metadata.get("note") == "Neanderthal")
        assert gig.nodes[archaic].time == 50
        assert self.whole_copies(gig, int(archaic)) == STRUCTURES["H1a"]

    def test_lengths_grow_with_copy_number(self, gig):
        lengths = {
            gig.nodes[u].metadata["structure"]: gig.sequence_length(int(u)) for u in gig.sample_nodes(time=0).ids
        }
        for a, b in [("H1a", "H3r"), ("H3r", "H5"), ("H5", "H7"), ("H7", "H9")]:
            assert lengths[a] < lengths[b]

    def test_an_inverted_copy(self, gig):
        # H3r has its middle AMY1 copy in the opposite orientation to the first
        (h3r,) = (u for u in gig.sample_nodes(time=0).ids if gig.nodes[u].metadata["structure"] == "H3r")
        (gene,) = (g for g in annotations.anchored(gig, "genes") if g.info["name"] == "AMY1")
        pieces = annotations.descent(gig, [gene], nodes=[int(h3r)])[int(h3r)][0]
        assert sorted(piece.to_node.sign for piece in pieces) == [-1, 1, 1]
