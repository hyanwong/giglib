import json

import numpy as np
import pytest
import tskit

import giglib as gigl
from giglib import fileformat, provenance


def parent_and_child():
    tables = gigl.Tables()
    p = tables.nodes.add_row(1)
    c = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.iedges.add_row(c, p, child_right=10)
    tables.validate()
    return tables


def commands(tables):
    return [json.loads(row.record)["parameters"]["command"] for row in tables.provenances]


class TestMakeRecord:
    def test_follows_tskit_schema(self):
        record = json.loads(provenance.make_record({"command": "test"}))
        tskit.validate_provenance(record)
        assert record["software"] == {"name": "giglib", "version": gigl.__version__}
        assert record["parameters"] == {"command": "test"}

    def test_values_that_json_cant_represent(self):
        parameters = {"command": "test", "n": np.int64(3), "a": np.array([1, 2]), "f": len, "t": (1, 2)}
        assert json.loads(provenance.make_record(parameters))["parameters"] == {
            "command": "test",
            "n": 3,
            "a": [1, 2],
            "f": "builtins.len",
            "t": [1, 2],
        }

    def test_non_finite_numbers(self):
        record = provenance.make_record({"command": "test", "x": [np.inf, -np.inf, np.nan]})
        assert json.loads(record)["parameters"]["x"] == ["inf", "-inf", "nan"]

    def test_anything_else_recorded_by_repr_with_a_warning(self):
        with pytest.warns(UserWarning, match="recorded by its repr"):
            record = provenance.make_record({"command": "test", "s": {1}})
        assert json.loads(record)["parameters"]["s"] == "{1}"

    def test_dict_keys(self):
        record = provenance.make_record({"command": "test", "d": {np.int64(0): 1, (1, 2): 2, None: 3}})
        assert json.loads(record)["parameters"]["d"] == {"0": 1, "[1, 2]": 2, "null": 3}


class TestProvenanceTable:
    def test_add_row(self):
        tables = gigl.Tables()
        assert tables.provenances.add_row("{}", timestamp="2027-01-01") == 0
        assert tables.provenances[0] == ("2027-01-01", "{}")

    def test_default_timestamp(self):
        tables = gigl.Tables()
        tables.provenances.add_row("{}")
        assert tables.provenances[0].timestamp.startswith("20")

    @pytest.mark.parametrize(("record", "timestamp"), [({}, "2027"), ("{}", 2027)])
    def test_strings_only(self, record, timestamp):
        with pytest.raises(TypeError, match="must be strings"):
            gigl.Tables().provenances.add_row(record, timestamp=timestamp)

    def test_frozen(self):
        tables = gigl.Tables()
        tables.freeze()
        with pytest.raises(ValueError, match="can't be changed"):
            tables.provenances.add_row("{}")

    def test_kept_by_copy(self):
        tables = gigl.Tables()
        tables.provenances.add_row("{}")
        assert tables.copy().provenances[0] == tables.provenances[0]

    def test_graph(self):
        tables = parent_and_child()
        tables.provenances.add_row("{}", timestamp="2027")
        (row,) = tables.graph().provenances
        assert row == ("2027", "{}", 0)


class TestEquals:
    def test_tables_of_different_lengths(self):
        tables, other = gigl.Tables(), gigl.Tables()
        tables.provenances.add_row("{}")
        assert tables.provenances != other.provenances
        tables.nodes.add_row(0)
        assert tables.nodes != other.nodes

    def test_provenance_compared(self):
        tables = gigl.Tables()
        other = tables.copy()
        other.provenances.add_row("{}")
        assert tables != other
        assert tables.equals(other, ignore_provenance=True)

    def test_ignore_timestamps(self):
        tables, other = gigl.Tables(), gigl.Tables()
        tables.provenances.add_row("{}", timestamp="2027")
        other.provenances.add_row("{}", timestamp="2028")
        assert tables != other
        assert tables.equals(other, ignore_timestamps=True)
        other.provenances.add_row("{}", timestamp="2028")
        assert not tables.equals(other, ignore_timestamps=True)


class TestSaved:
    def test_round_trip(self, tmp_path):
        tables = gigl.Tables()
        tables.provenances.add_row('{"a": "é"}', timestamp="2027")
        tables.provenances.add_row("{}", timestamp="2028")
        tables.dump(tmp_path / "x.gig")
        loaded = gigl.Tables.load(tmp_path / "x.gig")
        assert loaded == tables
        assert list(loaded.provenances) == list(tables.provenances)

    def test_offsets_must_agree(self):
        tables = gigl.Tables()
        tables.provenances.add_row("{}")
        arrays, attributes = fileformat.to_arrays(tables)
        arrays["provenances/record_offset"] = np.array([0], dtype="<u8")
        with pytest.raises(gigl.FileFormatError, match="different lengths"):
            fileformat.from_arrays(arrays, attributes)

    def test_offsets_needed(self):
        arrays, attributes = fileformat.to_arrays(gigl.Tables())
        for column in ("timestamp", "record"):
            arrays[f"provenances/{column}_offset"] = np.array([], dtype="<u8")
        with pytest.raises(gigl.FileFormatError, match="at least one entry"):
            fileformat.from_arrays(arrays, attributes)


class TestTreeSequences:
    def test_from_tree_sequence(self, simple_ts):
        tables = gigl.Tables.from_tree_sequence(simple_ts)
        assert len(tables.provenances) == simple_ts.num_provenances + 1
        for row, ts_row in zip(tables.provenances, simple_ts.provenances()):
            assert row == (ts_row.timestamp, ts_row.record)
        assert json.loads(tables.provenances[-1].record)["parameters"] == {
            "command": "from_tree_sequence",
            "chromosome": 0,
        }

    def test_to_tree_sequence(self):
        tables = parent_and_child()
        tables.provenances.add_row("{}", timestamp="2027")
        ts = tables.graph().to_tree_sequence()
        assert ts.num_provenances == 2
        assert (ts.provenance(0).timestamp, ts.provenance(0).record) == ("2027", "{}")
        assert json.loads(ts.provenance(1).record)["parameters"] == {
            "command": "to_tree_sequence",
            "chromosome": 0,
            "sequence_length": 10,
            "infinite_time": None,
        }


class TestSimplify:
    def test_recorded(self):
        tables = parent_and_child()
        tables.simplify([1], horizon=5)
        assert json.loads(tables.provenances[0].record)["parameters"] == {
            "command": "simplify",
            "samples": [1],
            "horizon": 5,
            "keep": None,
            "iedges_only": False,
        }

    def test_samples_iterator(self):
        tables = parent_and_child()
        tables.simplify(iter([1]))
        assert json.loads(tables.provenances[0].record)["parameters"]["samples"] == [1]

    def test_not_recorded(self):
        tables = parent_and_child()
        tables.simplify(record_provenance=False)
        assert len(tables.provenances) == 0

    def test_graph(self):
        gig = parent_and_child().graph()
        assert commands(gig.simplify().tables) == ["simplify"]
        assert len(gig.simplify(record_provenance=False).provenances) == 0

    def test_trim_to_ancestry_not_recorded(self):
        tables = parent_and_child()
        tables.trim_to_ancestry()
        assert len(tables.provenances) == 0
