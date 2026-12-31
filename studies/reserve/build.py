"""Prepare an isolated CPU receiver with two extra immutable buffers."""
from pathlib import Path
from shutil import copyfile
from replication.bank import require, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT/"build/reserve"


def build():
    src = ROOT/"src/runtime"
    BUILD.mkdir(parents=True, exist_ok=True)
    require(digest(src/"receiver.cpp") == "acb8821f0c3df1e7ed6d2955d02d9aa231db5834e371816d9db46913b09c0c0d"
            and digest(src/"replicate.cpp") == "ce0fd63d0d2efa910ee0f748cb7f536c73e316b70c9d3b1297b9efdf58e4ffd5",
            "unknown receiver revision")
    text = (src/"receiver.cpp").read_text()
    for key, replacement in (("admit::Budget alloc;", "reserve::Controller alloc;"),
                             ("admit::valid(", "reserve::valid("),
                             ("admit::score(", "reserve::score(")):
        require(text.count(key) == 1, "receiver hook changed")
        text = text.replace(key, replacement)
    (BUILD/"receiver.cpp").write_text('#include "reserve.hpp"\n' + text)
    copyfile(src/"replicate.cpp", BUILD/"replicate.cpp")


if __name__ == "__main__":
    build()
