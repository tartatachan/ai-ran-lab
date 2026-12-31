"""Prepare an isolated build from the locked receiver. Never rewrite the reference."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/"src/runtime"
OUT = ROOT/"build/mac_timing"


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for k,h in [("receiver.cpp","acb8821f0c3df1e7ed6d2955d02d9aa231db5834e371816d9db46913b09c0c0d"),
                ("replicate.cpp","ce0fd63d0d2efa910ee0f748cb7f536c73e316b70c9d3b1297b9efdf58e4ffd5")]:
        if sha256((SRC/k).read_bytes()).hexdigest()!=h:
            raise ValueError("receiver source drift")
    text = (SRC/"receiver.cpp").read_text()
    anchor = "            ++m.completed;"
    if text.count(anchor)!=1:
        raise ValueError("cannot identify replay callback")
    # Called only after ready is stamped. Every subsequent read still checks its
    # absolute due time. No skipping, no new history reset, no early ADC access.
    text = '#include "pacer.hpp"\n' + text.replace(anchor, anchor + """
            if (pace && high)
                macpace::local.idle(f.index, r.target, r.ready);""")
    (OUT/"receiver.cpp").write_text(text)
    copyfile(SRC/"replicate.cpp", OUT/"replicate.cpp")


if __name__ == "__main__":
    build()
