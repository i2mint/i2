"""Tests of the input and output transformers of ``i2.io_trans``"""

import json

import pytest

from i2.io_trans import JSONAnnotAndDfltIoTrans, cast_to_jdict, cast_to_list


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_cast_to_jdict_reads_the_file_of_a_path(tmp_path, encoding):
    content = {"name": "Zoë", "sizes": [1, 2.5, None]}
    path = tmp_path / "order.json"
    path.write_text(json.dumps(content, ensure_ascii=False), encoding=encoding)

    assert cast_to_jdict(str(path)) == content
    assert cast_to_jdict(f"  {path}\n") == content


def test_a_dict_or_list_argument_can_be_a_json_file(tmp_path):
    options, items = tmp_path / "options.json", tmp_path / "items.json"
    options.write_text('{"wrap": true}')
    items.write_text('["pear", "plum"]')

    @JSONAnnotAndDfltIoTrans()
    def order(options: dict, items: list):
        return options, items

    assert order(str(options), str(items)) == ({"wrap": True}, ["pear", "plum"])
    assert cast_to_list(str(items)) == ["pear", "plum"]


def test_cast_to_jdict_of_a_file_that_is_not_json(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("two pears")
    with pytest.raises(json.JSONDecodeError):
        cast_to_jdict(str(path))
