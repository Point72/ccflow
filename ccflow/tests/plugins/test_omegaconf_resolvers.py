import sys
from datetime import date
from pathlib import Path
from socket import gethostname
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

import ccflow
from ccflow import BaseModel, ModelRegistry
from ccflow.plugins.omegaconf_resolvers import register_omegaconf_resolver


class Leaf(BaseModel):
    x: int = 0


class Node(BaseModel):
    one: Leaf | None = None
    off: Leaf | None = None
    many: dict[str, Leaf] | None = None


def test_today_resolver():
    conf = OmegaConf.create({"date": "${today_at_tz:America/New_York}"})
    assert isinstance(conf["date"], date)


def test_list_to_static_dict():
    conf = OmegaConf.create({"out": "${list_to_static_dict:[a,b,c], 1}"})
    assert conf["out"] == {"a": 1, "b": 1, "c": 1}


def test_dict_from_tuples():
    conf = OmegaConf.create({"out": "${dict_from_tuples:[[a,1],[b,2],[c,3]]}"})
    assert conf["out"] == {"a": 1, "b": 2, "c": 3}


def test_trim_null_values():
    conf = OmegaConf.create({"out": "${trim_null_values:{a:1,b:null,c:3}}"})
    assert conf["out"] == {"a": 1, "c": 3}


def test_replace():
    conf = OmegaConf.create({"out": "${replace:abcde,b,z}"})
    assert conf["out"] == "azcde"


def test_split():
    conf = OmegaConf.create({"out": "${split:a-b-c-d-e,-}"})
    assert conf["out"] == ["a", "b", "c", "d", "e"]


def test_join():
    conf = OmegaConf.create({"out": "${join:[a,b,c,d,e],-}"})
    assert conf["out"] == "a-b-c-d-e"


def test_user_home():
    conf = OmegaConf.create({"out": "${user_home:}"})
    assert conf["out"] == str(Path.home())


def test_hostname():
    conf = OmegaConf.create({"out": "${hostname:}"})
    assert conf["out"] == gethostname()


def test_is_none_or_empty():
    conf = OmegaConf.create({"out": "${is_none_or_empty:abc}"})
    assert conf["out"] is False
    conf = OmegaConf.create({"out": "${is_none_or_empty:''}"})
    assert conf["out"] is True
    conf = OmegaConf.create({"out": "${is_none_or_empty:null}"})
    assert conf["out"] is True


def test_is_not():
    conf = OmegaConf.create({"out": "${is_not:true}"})
    assert conf["out"] is False
    conf = OmegaConf.create({"out": "${is_not:false}"})
    assert conf["out"] is True


def test_if_else():
    conf = OmegaConf.create({"out": "${if_else:true,1,2}"})
    assert conf["out"] == 1
    conf = OmegaConf.create({"out": "${if_else:false,1,2}"})
    assert conf["out"] == 2


def test_is_provided():
    conf = OmegaConf.create({"out": "${is_provided:abc}"})
    assert conf["out"] is False
    conf = OmegaConf.create({"parent": {"out": "${is_provided:abc}"}})
    assert conf["parent"]["out"] is False
    conf = OmegaConf.create({"parent": {"abc": True, "out": "${is_provided:abc}"}})
    assert conf["parent"]["out"] is True


def test_is_missing():
    conf = OmegaConf.create({"out": "${is_missing:abc}"})
    assert conf["out"] is True
    conf = OmegaConf.create({"parent": {"out": "${is_missing:abc}"}})
    assert conf["parent"]["out"] is True
    conf = OmegaConf.create({"parent": {"abc": True, "out": "${is_missing:abc}"}})
    assert conf["parent"]["out"] is False


def test_cmd_resolver():
    conf = OmegaConf.create({"out": "${cmd:echo foo}"})
    assert conf["out"] == "foo"


def test_ref():
    conf = OmegaConf.create(
        {"a": {"b": 1, "c": None}, "c": None, "out": "${cc.ref:a}", "nested": "${cc.ref:a.b}", "null": "${cc.ref:c}", "absent": "${cc.ref:d}"}
    )
    assert conf["out"] == "/a"
    assert conf["nested"] == "/a/b"
    assert conf["null"] is None
    assert conf["absent"] is None
    conf = OmegaConf.create(
        {"a": {"c": None}, "nested_null": "${cc.ref:a.c}", "nested_absent": "${cc.ref:a.d}", "null_parent": "${cc.ref:c.d}", "c": None}
    )
    assert conf["nested_null"] is None
    assert conf["nested_absent"] is None
    assert conf["null_parent"] is None


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ({"leaves": {"a": 1}, "out": "${cc.ref:leavs.a}"}, "does not contain"),
        ({"a": "???", "out": "${cc.ref:a}"}, "Missing mandatory value"),
        ({"a": "???", "out": "${cc.ref:a.b}"}, "Missing mandatory value"),
        ({"a": {"b": 1}, "out": "${cc.ref:.a}"}, "relative config key"),
    ],
    ids=["absent_parent", "missing", "missing_parent", "relative"],
)
def test_ref_rejects(value, match):
    with pytest.raises(InterpolationResolutionError, match=match):
        OmegaConf.create(value)["out"]


def test_refs():
    conf = OmegaConf.create(
        {"a": {"b": {"x": 1, "y": None, "z": 2}, 1: {"x": 1}}, "out": "${cc.refs:a.b}", "absent": "${cc.refs:c}", "ints": "${cc.refs:a}"}
    )
    assert conf["out"] == {"x": "/a/b/x", "z": "/a/b/z"}
    assert conf["absent"] == {}
    assert conf["ints"] == {"b": "/a/b", "1": "/a/1"}


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ({"a": [1, 2], "out": "${cc.refs:a}"}, "holds a ListConfig, not a mapping"),
        ({"a": 1, "out": "${cc.refs:a}"}, "holds a int, not a mapping"),
        ({"a": "???", "out": "${cc.refs:a}"}, "Missing mandatory value"),
        ({"a": {}, "out": "${cc.refs:b.c}"}, "does not contain"),
    ],
    ids=["list", "scalar", "missing", "absent_parent"],
)
def test_refs_rejects(value, match):
    with pytest.raises(InterpolationResolutionError, match=match):
        OmegaConf.create(value)["out"]


def test_new_resolvers_are_only_registered_with_the_prefix():
    for name in ("ref", "refs", "read_text"):
        assert OmegaConf.has_resolver(f"cc.{name}")
        assert not OmegaConf.has_resolver(name)


def test_read_text(tmp_path):
    (tmp_path / "prompt.md").write_text("# Prompt\n")
    conf = OmegaConf.create({"out": f"${{cc.read_text:{tmp_path / 'prompt.md'}}}"})
    assert conf["out"] == "# Prompt\n"

    resource = "config/function/scale.yaml"
    conf = OmegaConf.create({"out": f"${{cc.read_text:ccflow.examples.calculator,{resource}}}"})
    assert conf["out"] == (Path(ccflow.__file__).parent / "examples" / "calculator" / resource).read_text()


def test_read_text_rejects_interpolation(tmp_path):
    (tmp_path / "prompt.md").write_text("${cc.cmd:echo executed}")
    conf = OmegaConf.create({"out": f"${{cc.read_text:{tmp_path / 'prompt.md'}}}"})
    with pytest.raises(InterpolationResolutionError, match="does not accept text containing"):
        conf["out"]


def test_ref_and_refs_share_registered_models():
    leaf = {"_target_": f"{__name__}.Leaf"}
    conf = OmegaConf.create(
        {
            "leaves": {"a": {**leaf, "x": 1}, "b": {**leaf, "x": 2}, "c": None},
            "nothing": None,
            "node": {"_target_": f"{__name__}.Node", "one": "${cc.ref:leaves.a}", "off": "${cc.ref:nothing}", "many": "${cc.refs:leaves}"},
        }
    )
    registry = ModelRegistry(name="test").load_config(conf)
    node = registry["node"]
    assert node.one is registry["leaves/a"]
    assert node.off is None
    assert list(node.many) == ["a", "b"]
    assert all(model is registry[f"leaves/{name}"] for name, model in node.many.items())


def test_ref_and_refs_share_models_in_a_lazy_registry():
    leaf = {"_target_": f"{__name__}.Leaf"}
    conf = OmegaConf.create(
        {
            "lazy": {
                "_target_": "ccflow.base.LazyRegistry",
                "_recursive_": False,
                "leaves": {"a": {**leaf, "x": 1}, "b": {**leaf, "x": 2}},
                "node": {"_target_": f"{__name__}.Node", "one": "${cc.ref:lazy.leaves.a}", "many": "${cc.refs:lazy.leaves}"},
            }
        }
    )
    registry = ModelRegistry(name="test").load_config(conf)
    node = registry["lazy/node"]
    assert node.one is registry["lazy/leaves/a"]
    assert all(model is registry[f"lazy/leaves/{name}"] for name, model in node.many.items())


def test_ref_relative_to_a_config_key_raises(tmp_path):
    leaf = {"_target_": f"{__name__}.Leaf"}
    path = tmp_path / "config.yaml"
    OmegaConf.save({"sub": {"leaves": {"a": leaf}, "node": {"_target_": f"{__name__}.Node", "one": "${cc.ref:leaves.a}"}}}, path)
    with pytest.raises(InterpolationResolutionError, match="does not contain"):
        ModelRegistry(name="test").load_config_from_path(path, config_key="sub")


def test_date():
    expected = "2025-06-01"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01, %F_%H-%M-%S}"})
    assert conf["out"] == f"{expected}_00-00-00"

    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_datetime():
    expected = "2025-06-01_12-30-00"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01T12:30, %F_%H-%M-%S}"})
    assert conf["out"] == expected

    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01T12:30, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_str_date():
    expected = "2025-06-01"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01, %F_%H-%M-%S}"})
    assert conf["out"] == f"{expected}_00-00-00"

    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_str_datetime():
    expected = "2025-06-01_12-30-00"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01T12:30:00, %F_%H-%M-%S}"})
    assert conf["out"] == expected

    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01T12:30:00, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_listconfig_date():
    expected = "2025-06-01"

    conf = OmegaConf.create({"out": "${strftime:[2025-06-01], %F_%H-%M-%S}"})
    assert conf["out"] == f"{expected}_00-00-00"
    conf2 = OmegaConf.create({"out": "${strftime:[2025-06-01], %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_listconfig_datetime():
    expected = "2025-06-01_12-30-00"

    conf = OmegaConf.create({"out": "${strftime:[2025-06-01T12:30:00], %F_%H-%M-%S}"})
    assert conf["out"] == expected
    conf2 = OmegaConf.create({"out": "${strftime:[2025-06-01T12:30:00], %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_dictconfig_date():
    expected = "2025-06-01"

    conf = OmegaConf.create({"out": "${strftime:{dt: 2025-06-01}, %F_%H-%M-%S}"})
    assert conf["out"] == f"{expected}_00-00-00"
    conf2 = OmegaConf.create({"out": "${strftime:{dt: 2025-06-01}, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_dictconfig_datetime():
    expected = "2025-06-01_12-30-00"

    conf = OmegaConf.create({"out": "${strftime:{dt: 2025-06-01T12:30}, %F_%H-%M-%S}"})
    assert conf["out"] == expected
    conf2 = OmegaConf.create({"out": "${strftime:{dt: 2025-06-01T12:30}, %F_%H-%M-%S, %F}"})
    assert conf2["out"] == expected


def test_timezone():
    expected = "2025-06-01_12-30-00_-0500"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01T12:30-0500, %F_%H-%M-%S_%z}"})
    assert conf["out"] == expected
    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01T12:30-0500, %F_%H-%M-%S_%z, %F}"})
    assert conf2["out"] == expected

    expected = "2025-06-01_12-30-00_UTC"

    conf = OmegaConf.create({"out": "${strftime:2025-06-01T12:30Z, %F_%H-%M-%S_%Z}"})
    assert conf["out"] == expected
    conf2 = OmegaConf.create({"out": "${strftime:2025-06-01T12:30Z, %F_%H-%M-%S_%Z, %F}"})
    assert conf2["out"] == expected


@patch.object(sys, "argv", ["test_script.py", "param1=value1", "param2=value2"])
def test_param_resolver_all():
    expected = {"param1": "value1", "param2": "value2"}

    conf = OmegaConf.create({"out": "${param:}"})
    assert conf["out"] == expected


@patch.object(sys, "argv", ["test_script.py", "param1=value1"])
def test_param_resolver_single():
    expected = "value1"
    conf = OmegaConf.create({"out": "${param:param1}"})
    assert conf["out"] == expected


@patch.object(sys, "argv", ["test_script.py"])
def test_param_resolver_no_params():
    conf = OmegaConf.create({"out": "${param:param1}"})
    assert conf["out"] == ""


def test_register_alias():
    conf = OmegaConf.create({"out": "${cc.cmd:echo foo}"})
    assert conf["out"] == "foo"


def test_register_registered():
    register_omegaconf_resolver("cc.cmd", lambda x: x.split(" ")[0], replace=False)
    conf = OmegaConf.create({"out": "${cc.cmd:echo foo}"})
    assert conf["out"] == "foo"

    # Now replace
    register_omegaconf_resolver("cc.cmd", lambda x: x.split(" ")[0], replace=True)
    conf = OmegaConf.create({"out": "${cc.cmd:echo foo}"})
    assert conf["out"] == "echo"
