from giglib.constants import ValidityFlags


class TestValidityFlags:
    def test_validity_flags(self):
        for flag in ValidityFlags:
            if flag.name.startswith("IEDGES_"):
                assert flag in ValidityFlags.IEDGES_ALL

    def test_gig(self):
        assert ValidityFlags.IEDGES_ALL in ValidityFlags.GIG
        assert ValidityFlags.IEDGES_COMBO_NODE_TABLE in ValidityFlags.GIG
        assert ValidityFlags.IEDGES_COMBO_STANDALONE in ValidityFlags.GIG

    def test_iedges_standalone(self):
        # The standalone requirements are those that don't need the node table
        assert ValidityFlags.IEDGES_COMBO_STANDALONE | ValidityFlags.IEDGES_COMBO_NODE_TABLE == ValidityFlags.IEDGES_ALL
        assert ValidityFlags.IEDGES_COMBO_STANDALONE & ValidityFlags.IEDGES_COMBO_NODE_TABLE == 0

    def test_iedges_from_tskit(self):
        flags = ValidityFlags.IEDGES_FROM_TSKIT
        assert flags in ValidityFlags.IEDGES_ALL
        # tskit edges are sorted differently
        assert flags & ValidityFlags.IEDGES_SORTED == 0
        assert flags | ValidityFlags.IEDGES_SORTED == ValidityFlags.IEDGES_ALL
