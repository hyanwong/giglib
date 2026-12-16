"""
A forward-time simulator with no recombination: each child inherits each chromosome whole.
"""

from .dtwf import DTWF_simulator


class DTWF_no_recombination_sim(DTWF_simulator):
    """
    A discrete-time Wright-Fisher model in which no recombination takes place,
    but a random parent is chosen for each chromosome.
    """

    def plan_inheritance(self, parent_nodes, recombination_rate, rng):
        "Plan inheritance from a randomly chosen parent genome for each chromosome."
        if recombination_rate != 0:
            raise ValueError("Recombination rate must be zero for this simulation.")
        mum, dad = parent_nodes
        if self.tables.iedges.edges_exist_for_child(mum) != self.tables.iedges.edges_exist_for_child(dad):
            raise ValueError("Cannot combine parents with and without previous ancestry")
        if self.tables.iedges.edges_exist_for_child(mum):
            # Has previous ancestry, so we need to check the chromosomes
            mum_chroms = self.tables.iedges.chromosomes_as_child(mum)
            if mum_chroms != self.tables.iedges.chromosomes_as_child(dad):
                raise ValueError("Parents must have the same chromosome IDs")
            chromosomes = mum_chroms
            rand_parent = rng.integers(2, size=len(chromosomes))
            seq_lens = {
                ch: self.tables.iedges.max_pos_as_child(parent_nodes[idx], chromosome=ch)
                for ch, idx in zip(chromosomes, rand_parent)
            }
        else:
            rand_parent = rng.integers(2, size=len(self.seq_lens))
            seq_lens = self.seq_lens
        return [
            {
                "parent": parent_nodes[idx],
                "child_left": 0,
                "child_right": rgt,
                "child_chromosome": chrom,
                "parent_chromosome": chrom,
            }
            for idx, (chrom, rgt) in zip(rand_parent, seq_lens.items())
        ]
