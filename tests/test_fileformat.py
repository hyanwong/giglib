import json
import shutil
import stat

import msprime
import numpy as np
import pytest
import zarr

import giglib as gigl
from giglib import fileformat
from tests.gigutil import chain_with_marks, random_tables


def round_trip(tables, tmp_path):
    path = tmp_path / "tables.gig"
    tables.dump(path)
    return gigl.Tables.load(path)


def assert_same_tables(loaded, tables):
    # Loaded tables are not validated, so compare them once both are
    tables.validate()
    loaded.validate()
    assert loaded == tables


def parent_and_child():
    tables = gigl.Tables()
    p = tables.nodes.add_row(1)
    c = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.iedges.add_row(c, p, child_right=10)
    return tables


class TestRoundTrip:
    def test_empty_tables(self, tmp_path):
        tables = gigl.Tables()
        loaded = round_trip(tables, tmp_path)
        assert loaded == tables
        assert all(len(getattr(loaded, name)) == 0 for name in ("nodes", "iedges", "individuals", "mutations"))

    def test_empty_graph(self, tmp_path):
        gig = gigl.Tables().graph()
        gig.dump(tmp_path / "empty.gig")
        assert gigl.load(tmp_path / "empty.gig").tables == gig.tables

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_rearrangements(self, tmp_path, seed):
        # Inversions, duplications, deletions and unequal crossovers, with mutations
        tables = random_tables(seed, generations=20, size=10, recombination=0.2)
        assert np.any(tables.iedges.parent_left > tables.iedges.parent_right)  # inversions
        assert_same_tables(round_trip(tables, tmp_path), tables)

    def test_mutation_flags(self, tmp_path):
        tables = chain_with_marks((1, 2, 1.5))
        tables.mutations.add_row(2, 0, "T", flags=1 << 20)
        tables.sort()
        loaded = round_trip(tables, tmp_path)
        assert_same_tables(loaded, tables)
        assert sorted(loaded.mutations.flags.tolist()) == [0, 0, 0, 0, int(gigl.MUTATION_IS_MARK), 1 << 20]

    def test_graph(self, tmp_path):
        gig = random_tables(1, generations=20, size=10, recombination=0.2).graph()
        gig.dump(tmp_path / "gig.gig")
        loaded = gigl.load(tmp_path / "gig.gig")
        assert isinstance(loaded, gigl.Graph)
        assert loaded.tables == gig.tables
        for u in gig.sample_nodes().ids:
            assert loaded.haplotype(u) == gig.haplotype(u)

    def test_inversion(self, tmp_path):
        tables = parent_and_child()
        tables.iedges.add_row(1, 0, child_left=10, child_right=20, parent_left=30, parent_right=20)
        loaded = round_trip(tables, tmp_path)
        assert loaded.iedges[1] == tables.iedges[1]
        assert loaded.iedges[1].parent_left == 30
        assert loaded.iedges[1].parent_right == 20

    def test_multiple_chromosomes(self, tmp_path):
        tables = parent_and_child()
        tables.iedges.add_row(1, 0, child_right=5, child_chromosome=3, parent_chromosome=2)
        tables.mutations.add_row(1, 4, "G", chromosome=3)
        loaded = round_trip(tables, tmp_path)
        assert list(loaded.iedges.child_chromosome) == [0, 3]
        assert list(loaded.iedges.parent_chromosome) == [0, 2]
        assert loaded.mutations[0].chromosome == 3
        assert_same_tables(loaded, tables)

    def test_edge_ids(self, tmp_path):
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0)
        tables.iedges.add_row(1, 0, child_right=5, edge=7)
        assert round_trip(tables, tmp_path).iedges[0].edge == 7

    def test_mutations(self, tmp_path):
        tables = parent_and_child()
        tables.mutations.add_row(0, 5, "A")  # unknown time
        tables.mutations.add_row(1, 5, "T", time=0.5)
        tables.mutations.add_row(1, 6, "ACGT--")  # a multi-character state
        tables.mutations.add_row(1, 7, "é")  # not ASCII
        loaded = round_trip(tables, tmp_path)
        assert [m.derived_state for m in loaded.mutations] == ["A", "T", "ACGT--", "é"]
        assert gigl.is_unknown_time(loaded.mutations[0].time)
        # The unknown time is the same NaN, bit for bit
        assert loaded.mutations.time.tobytes() == tables.mutations.time.tobytes()
        assert loaded.mutations[1].time == 0.5
        assert_same_tables(loaded, tables)

    def test_node_times_and_flags(self, tmp_path):
        tables = gigl.Tables()
        tables.nodes.add_row(np.inf)
        tables.nodes.add_row(1.5, flags=gigl.NODE_IS_SAMPLE | 2**10 | 2**31)
        loaded = round_trip(tables, tmp_path)
        assert loaded.nodes[0].time == np.inf
        assert loaded.nodes[1].flags == gigl.NODE_IS_SAMPLE | 2**10 | 2**31

    def test_individuals(self, tmp_path):
        tables = gigl.Tables()
        i = tables.individuals.add_row()
        j = tables.individuals.add_row(flags=3, location=[1.5, -2], parents=[i])
        tables.individuals.add_row(parents=[i, j], metadata={"name": "k"})
        tables.nodes.add_row(0, individual=j)
        loaded = round_trip(tables, tmp_path)
        assert loaded.individuals[0] == (0, (), (), None)
        assert loaded.individuals[1] == (3, (1.5, -2.0), (0,), None)
        assert loaded.individuals[2] == (0, (), (0, 1), {"name": "k"})
        assert loaded.nodes[0].individual == j
        assert loaded == tables

    def test_graph_attributes(self, tmp_path):
        tables = gigl.Tables(time_units="generations")
        tables.allele_complements = {"A": "T", "T": "A"}
        tables.metadata = {"my_simulator": {"seed": 1, "rates": [1e-8, 0.5], "done": False}}
        loaded = round_trip(tables, tmp_path)
        assert loaded.time_units == "generations"
        assert loaded.allele_complements == {"A": "T", "T": "A"}
        assert loaded.metadata == {"my_simulator": {"seed": 1, "rates": [1e-8, 0.5], "done": False}}
        assert loaded == tables

    def test_default_attributes(self, tmp_path):
        loaded = round_trip(gigl.Tables(), tmp_path)
        assert loaded.time_units == "unknown"
        assert loaded.allele_complements == dict(gigl.Tables().allele_complements)
        assert loaded.metadata is None

    def test_no_allele_complements(self, tmp_path):
        tables = gigl.Tables()
        tables.allele_complements = {}
        assert round_trip(tables, tmp_path).allele_complements == {}

    @pytest.mark.parametrize(
        "metadata",
        [None, {}, [], "", 0, -(2**70), 1.5, True, {"a": [1, None, "x", {"b": False}]}, "€"],
    )
    def test_metadata(self, tmp_path, metadata):
        tables = parent_and_child()
        tables.metadata = metadata
        tables.nodes.add_row(0, metadata=metadata)
        tables.individuals.add_row(metadata=metadata)
        tables.mutations.add_row(0, 1, "A", metadata=metadata)
        loaded = round_trip(tables, tmp_path)
        for value in (loaded.metadata, loaded.nodes[2].metadata, loaded.individuals[0].metadata):
            assert value == metadata
            assert type(value) is type(metadata)
        assert loaded.mutations[0].metadata == metadata
        assert loaded.nodes[0].metadata is None

    def test_from_tree_sequence(self, tmp_path):
        ts = msprime.sim_ancestry(5, sequence_length=100, recombination_rate=0.01, random_seed=1)
        ts = msprime.sim_mutations(ts, rate=0.01, random_seed=1)
        gig = gigl.Graph.from_tree_sequence(ts)
        gig.dump(tmp_path / "gig.gig")
        loaded = gigl.load(tmp_path / "gig.gig")
        assert loaded.tables == gig.tables
        assert loaded.to_tree_sequence().equals(gig.to_tree_sequence(), ignore_provenance=True)

    def test_loaded_tables_can_be_edited(self, tmp_path):
        loaded = round_trip(parent_and_child(), tmp_path)
        loaded.nodes.add_row(2)
        loaded.iedges.add_row(0, 2, child_right=10)
        loaded.sort()
        loaded.validate()
        assert len(loaded.iedges.ids_for_child(0)) == 1  # the index was rebuilt

    def test_loaded_tables_are_not_validated(self, tmp_path):
        tables = parent_and_child()
        tables.validate()
        assert round_trip(tables, tmp_path).iedges.validity_flags == 0

    def test_invalid_tables(self, tmp_path):
        # Tables that aren't a valid GIG (e.g. a simulation part way through) can be saved
        tables = gigl.Tables()
        tables.iedges.add_row(5, 6, child_right=10)  # nodes that don't exist
        loaded = round_trip(tables, tmp_path)
        assert loaded.iedges[0] == tables.iedges[0]
        with pytest.raises(ValueError):
            loaded.graph()

    def test_overwrites_file(self, tmp_path):
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)
        gigl.Tables(time_units="years").dump(path)
        loaded = gigl.Tables.load(path)
        assert len(loaded.nodes) == 0
        assert loaded.time_units == "years"

    def test_path_as_str(self, tmp_path):
        tables = parent_and_child()
        tables.dump(str(tmp_path / "tables.gig"))
        assert gigl.Tables.load(str(tmp_path / "tables.gig")) == tables

    def test_directory_store(self, tmp_path):
        tables = random_tables(1)
        tables.dump(zarr.storage.LocalStore(tmp_path / "tables.zarr"))
        loaded = gigl.Tables.load(zarr.storage.LocalStore(tmp_path / "tables.zarr", read_only=True))
        assert_same_tables(loaded, tables)

    def test_memory_store(self):
        tables = random_tables(1)
        store = zarr.storage.MemoryStore()
        tables.dump(store)
        assert_same_tables(gigl.Tables.load(store), tables)

    def test_many_rows(self, tmp_path, monkeypatch):
        # More rows than fit in a chunk
        monkeypatch.setattr(fileformat, "CHUNK_SIZE", 7)
        tables = random_tables(1, generations=10, size=5)
        assert_same_tables(round_trip(tables, tmp_path), tables)


class TestMetadataThatCannotBeSaved:
    @pytest.mark.parametrize(
        ("metadata", "message"),
        [
            ((1, 2), "tuple.*would be loaded as a list"),
            ({"a": (1, 2)}, "tuple"),
            (b"", "bytes can't be saved as JSON"),
            (b"abc", "bytes"),
            ({1: "a"}, "key 1 is not a str"),
            (float("nan"), "can't be saved as JSON"),
            (float("inf"), "can't be saved as JSON"),
            (np.int64(1), "of type int64"),
            (np.float64(1.5), "of type float64"),
            ({1, 2}, "of type set"),
            (np.zeros(2), "of type ndarray"),
            (object(), "of type object"),
        ],
    )
    def test_node_metadata(self, tmp_path, metadata, message):
        tables = parent_and_child()
        tables.nodes.add_row(0, metadata=metadata)
        with pytest.raises(ValueError, match=f"Cannot save the metadata of node 2: .*{message}"):
            tables.dump(tmp_path / "tables.gig")

    def test_individual_metadata(self, tmp_path):
        tables = gigl.Tables()
        tables.individuals.add_row(metadata=(1,))
        with pytest.raises(ValueError, match="the metadata of individual 0"):
            tables.dump(tmp_path / "tables.gig")

    def test_mutation_metadata(self, tmp_path):
        tables = parent_and_child()
        tables.mutations.add_row(0, 1, "A", metadata=b"x")
        with pytest.raises(ValueError, match="the metadata of mutation 0"):
            tables.dump(tmp_path / "tables.gig")

    def test_top_level_metadata(self, tmp_path):
        tables = gigl.Tables()
        tables.metadata = {"x": (1, 2)}
        with pytest.raises(ValueError, match="the top-level metadata"):
            tables.dump(tmp_path / "tables.gig")

    def test_allele_complements(self, tmp_path):
        tables = gigl.Tables()
        tables.allele_complements = {"A": 1}
        with pytest.raises(ValueError, match="allele_complements"):
            tables.dump(tmp_path / "tables.gig")

    def test_time_units(self, tmp_path):
        tables = gigl.Tables(time_units=1)
        with pytest.raises(ValueError, match="time_units"):
            tables.dump(tmp_path / "tables.gig")

    def test_metadata_that_contains_itself(self, tmp_path):
        metadata = []
        metadata.append(metadata)
        tables = parent_and_child()
        tables.nodes.add_row(0, metadata=metadata)
        with pytest.raises(ValueError, match="the metadata of node 2: it is nested too deeply, or contains itself"):
            tables.dump(tmp_path / "tables.gig")

    def test_shared_lists_can_be_saved(self, tmp_path):
        shared = [1, 2]
        tables = parent_and_child()
        tables.nodes.add_row(0, metadata=[shared, shared])
        tables.dump(tmp_path / "tables.gig")
        assert gigl.Tables.load(tmp_path / "tables.gig").nodes[2].metadata == [[1, 2], [1, 2]]

    def test_int_too_long_for_json(self, tmp_path):
        # Python won't convert an int of more than 4300 digits to a str (by default), so
        # this is found before the file is opened
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)
        tables = gigl.Tables()
        tables.metadata = 10**4301
        with pytest.raises(ValueError, match="Cannot save the top-level metadata"):
            tables.dump(path)
        assert gigl.Tables.load(path) == parent_and_child()

    def test_permissions_kept_when_replacing(self, tmp_path):
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)
        path.chmod(0o600)
        parent_and_child().dump(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_failure_while_writing(self, tmp_path, monkeypatch):
        # E.g. if zarr can't write the attributes: the file is written to a temporary
        # file, which is removed, so an existing file is unchanged
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)

        def fail(zarr, store, arrays, attributes):
            zarr.create_group(store, zarr_format=3, attributes={"partly": "written"})
            raise RecursionError("from zarr")

        monkeypatch.setattr(fileformat, "_write", fail)
        with pytest.raises(RecursionError, match="from zarr"):
            gigl.Tables().dump(path)
        assert gigl.Tables.load(path) == parent_and_child()
        assert list(tmp_path.iterdir()) == [path]

    def test_no_file_written(self, tmp_path):
        tables = gigl.Tables()
        tables.metadata = (1,)
        with pytest.raises(ValueError):
            tables.dump(tmp_path / "tables.gig")
        assert not (tmp_path / "tables.gig").exists()

    def test_existing_file_unchanged(self, tmp_path):
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)
        tables = gigl.Tables()
        tables.metadata = (1,)
        with pytest.raises(ValueError):
            tables.dump(path)
        assert gigl.Tables.load(path) == parent_and_child()


class TestMalformedFiles:
    @staticmethod
    def saved(tmp_path):
        """A directory store of valid tables, opened for editing"""
        tables = parent_and_child()
        tables.nodes.add_row(0, metadata={"a": 1})
        tables.mutations.add_row(0, 1, "A")
        path = tmp_path / "tables.zarr"
        tables.dump(zarr.storage.LocalStore(path))
        return path, zarr.open_group(zarr.storage.LocalStore(path), mode="r+")

    @staticmethod
    def load(path):
        return gigl.Tables.load(zarr.storage.LocalStore(path, read_only=True))

    def test_valid(self, tmp_path):
        path, _ = self.saved(tmp_path)
        assert len(self.load(path).nodes) == 3

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            gigl.Tables.load(tmp_path / "missing.gig")

    def test_not_a_zip_file(self, tmp_path):
        path = tmp_path / "tables.gig"
        path.write_text("not a GIG")
        with pytest.raises(gigl.FileFormatError, match="not a zip file"):
            gigl.Tables.load(path)

    def test_corrupt_zip_file(self, tmp_path):
        # The end record is intact (so zipfile.is_zipfile is True), but not the central
        # directory that it points to
        path = tmp_path / "tables.gig"
        parent_and_child().dump(path)
        data = path.read_bytes()
        path.write_bytes(data.replace(b"PK\x01\x02", b"XXXX"))
        with pytest.raises(gigl.FileFormatError, match="not a zip file"):
            gigl.Tables.load(path)

    def test_empty_directory(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(gigl.FileFormatError, match="no Zarr v3 group"):
            self.load(tmp_path / "empty")

    def test_other_zarr_group(self, tmp_path):
        zarr.create_group(zarr.storage.LocalStore(tmp_path / "other"), attributes={"x": 1})
        with pytest.raises(gigl.FileFormatError, match="Not a giglib file"):
            self.load(tmp_path / "other")

    def test_file_format_error_is_value_error(self):
        assert issubclass(gigl.FileFormatError, ValueError)

    @pytest.mark.parametrize("version", [[0, 1], [0, 3], [1, 0], [0], "0.2", None, [False, True], [0.0, 2.0]])
    def test_unsupported_version(self, tmp_path, version):
        path, root = self.saved(tmp_path)
        root.attrs["format_version"] = version
        with pytest.raises(gigl.FileFormatError, match="Cannot load a file of format version"):
            self.load(path)

    @pytest.mark.parametrize("key", ["time_units", "allele_complements", "metadata"])
    def test_missing_attribute(self, tmp_path, key):
        path, root = self.saved(tmp_path)
        attributes = dict(root.attrs)
        del attributes[key]
        root.attrs.clear()
        root.attrs.update(attributes)
        with pytest.raises(gigl.FileFormatError, match=key):
            self.load(path)

    def test_wrong_attribute_type(self, tmp_path):
        path, root = self.saved(tmp_path)
        root.attrs["time_units"] = 1
        with pytest.raises(gigl.FileFormatError, match="time_units"):
            self.load(path)

    def test_complement_not_a_str(self, tmp_path):
        path, root = self.saved(tmp_path)
        root.attrs["allele_complements"] = {"A": 1}
        with pytest.raises(gigl.FileFormatError, match="must be a str"):
            self.load(path)

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_top_level_metadata_not_finite(self, tmp_path, value):
        path, root = self.saved(tmp_path)
        root.attrs["metadata"] = {"x": value}
        with pytest.raises(gigl.FileFormatError, match="metadata attribute is not valid"):
            self.load(path)

    @pytest.mark.parametrize("text", [b"NaN", b"Infinity", b"-Infinity", b"1e999"])
    def test_row_metadata_not_finite(self, tmp_path, text):
        path, root = self.saved(tmp_path)
        data = np.frombuffer(text, dtype="u1")
        root["nodes"].create_array("metadata", shape=data.shape, dtype="u1", overwrite=True)[:] = data
        offsets = np.array([0, len(data), len(data), len(data)], dtype="<u8")
        root["nodes"].create_array("metadata_offset", shape=offsets.shape, dtype="<u8", overwrite=True)[:] = offsets
        with pytest.raises(gigl.FileFormatError, match="nodes/metadata of row 0 is not valid"):
            self.load(path)

    def test_metadata_nested_too_deeply(self, monkeypatch):
        # How deeply JSON can be nested before decoding it raises a RecursionError
        # depends on the version of Python (3.15 decodes 100,000 levels), so the error
        # is simulated
        def decode(text):
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(fileformat._JSON_DECODER, "decode", decode)
        with pytest.raises(gigl.FileFormatError, match="nodes/metadata of row 0 is not valid: it is nested too deeply"):
            fileformat.decode_json(b"[[]]", "nodes/metadata of row 0")

    def test_row_metadata_not_utf8(self, tmp_path):
        # json.loads would read this as "A" in UTF-16
        path, root = self.saved(tmp_path)
        data = np.frombuffer('"A"'.encode("utf-16"), dtype="u1")
        root["nodes"].create_array("metadata", shape=data.shape, dtype="u1", overwrite=True)[:] = data
        offsets = np.array([0, len(data), len(data), len(data)], dtype="<u8")
        root["nodes"].create_array("metadata_offset", shape=offsets.shape, dtype="<u8", overwrite=True)[:] = offsets
        with pytest.raises(gigl.FileFormatError, match="nodes/metadata of row 0 is not valid"):
            self.load(path)

    def test_array_metadata_not_json(self, tmp_path):
        path, _ = self.saved(tmp_path)
        (path / "nodes" / "time" / "zarr.json").write_text("{not json")
        with pytest.raises(gigl.FileFormatError, match="array nodes/time is malformed"):
            self.load(path)

    @pytest.mark.parametrize("node", ["", "nodes", "nodes/time"])
    @pytest.mark.parametrize("content", ["null", "[]", "1"])
    def test_zarr_json_not_an_object(self, tmp_path, node, content):
        # The zarr.json of the root group, a table, or a column
        path, _ = self.saved(tmp_path)
        (path / node / "zarr.json").write_text(content)
        with pytest.raises(gigl.FileFormatError):
            self.load(path)

    def test_corrupt_chunk(self, tmp_path):
        path, _ = self.saved(tmp_path)
        (path / "nodes" / "time" / "c" / "0").write_bytes(b"not a chunk")
        with pytest.raises(gigl.FileFormatError, match="array nodes/time is malformed"):
            self.load(path)

    def test_table_is_an_array(self, tmp_path):
        path, root = self.saved(tmp_path)
        root.create_array("nodes", shape=(1,), dtype="i8", overwrite=True)
        with pytest.raises(gigl.FileFormatError, match="nodes table must be a Zarr group"):
            self.load(path)

    def test_column_is_a_group(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["nodes"].create_group("time", overwrite=True)
        with pytest.raises(gigl.FileFormatError, match="nodes/time must be a Zarr array"):
            self.load(path)

    def test_missing_table(self, tmp_path):
        path, _ = self.saved(tmp_path)
        shutil.rmtree(path / "individuals")
        with pytest.raises(gigl.FileFormatError, match="individuals table is missing"):
            self.load(path)

    @pytest.mark.parametrize("array", ["iedges/child", "nodes/metadata", "mutations/derived_state_offset"])
    def test_missing_array(self, tmp_path, array):
        path, _ = self.saved(tmp_path)
        shutil.rmtree(path / array)
        with pytest.raises(gigl.FileFormatError, match=f"array {array} is missing"):
            self.load(path)

    def test_wrong_type(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["iedges"].create_array("child", shape=(1,), dtype="i4", overwrite=True)
        with pytest.raises(gigl.FileFormatError, match="iedges/child must be one-dimensional, of type int64"):
            self.load(path)

    def test_wrong_shape(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["iedges"].create_array("child", shape=(1, 1), dtype="i8", overwrite=True)
        with pytest.raises(gigl.FileFormatError, match="iedges/child must be one-dimensional"):
            self.load(path)

    def test_columns_of_different_lengths(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["iedges"].create_array("child", shape=(2,), dtype="i8", overwrite=True)
        with pytest.raises(gigl.FileFormatError, match="columns of the iedges table have different lengths"):
            self.load(path)

    @pytest.mark.parametrize(
        "offsets",
        [
            [0, 15],  # too few
            [1, 4, 8, 15],  # doesn't start at 0
            [0, 4, 8, 14],  # doesn't end at the length of the data
            [0, 9, 4, 15],  # decreases
        ],
    )
    def test_bad_offsets(self, tmp_path, offsets):
        path, root = self.saved(tmp_path)
        assert root["nodes/metadata"].shape == (15,)  # null, null, {"a":1}
        array = root["nodes"].create_array("metadata_offset", shape=(len(offsets),), dtype="<u8", overwrite=True)
        array[:] = offsets
        with pytest.raises(gigl.FileFormatError, match="nodes/metadata_offset"):
            self.load(path)

    def test_metadata_not_json(self, tmp_path):
        path, root = self.saved(tmp_path)
        data = root["nodes/metadata"][:]
        data[0] = ord("x")  # "xull"
        root["nodes/metadata"][:] = data
        with pytest.raises(gigl.FileFormatError, match="nodes/metadata of row 0 is not valid"):
            self.load(path)

    def test_mark_with_derived_state(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["mutations/flags"][:] = [gigl.MUTATION_IS_MARK]
        with pytest.raises(ValueError, match="derived_state must be empty"):
            self.load(path)

    def test_derived_state_not_utf8(self, tmp_path):
        path, root = self.saved(tmp_path)
        root["mutations/derived_state"][:] = [0xFF]
        with pytest.raises(gigl.FileFormatError, match="mutations/derived_state is not valid"):
            self.load(path)


class TestFormat:
    # The arrays and attributes of a file, as described in the design note on the format
    def test_arrays_and_attributes(self):
        tables = parent_and_child()
        tables.nodes.add_row(0, metadata={"a": 1})
        tables.individuals.add_row(location=[1.5], parents=[])
        tables.mutations.add_row(0, 1, "AC")
        arrays, attributes = fileformat.to_arrays(tables)
        assert attributes["format_name"] == "giglib"
        assert attributes["format_version"] == [0, 2]
        assert arrays["nodes/time"].dtype == np.dtype("<f8")
        assert arrays["iedges/child_chromosome"].dtype == np.dtype("<i2")
        assert arrays["nodes/metadata"].tobytes() == b'nullnull{"a":1}'
        assert list(arrays["nodes/metadata_offset"]) == [0, 4, 8, 15]
        assert list(arrays["individuals/location"]) == [1.5]
        assert list(arrays["individuals/parents_offset"]) == [0, 0]
        assert arrays["mutations/derived_state"].tobytes() == b"AC"
        expected = {f"{t}/{c}" for t, cols in fileformat.COLUMNS.items() for c in cols}
        expected |= {
            f"{t}/{c}{suffix}" for t, cols in fileformat.RAGGED.items() for c in cols for suffix in ("", "_offset")
        }
        assert set(arrays) == expected
        json.dumps(attributes)  # the attributes can be written as JSON

    def test_zip_file_holds_a_zarr_group(self, tmp_path):
        parent_and_child().dump(tmp_path / "tables.gig")
        root = zarr.open_group(zarr.storage.ZipStore(tmp_path / "tables.gig", mode="r"), mode="r")
        assert root.attrs["format_name"] == "giglib"
        assert list(root["iedges/child"][:]) == [1]
