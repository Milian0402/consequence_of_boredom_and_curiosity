"""Preserve Apple's nonvolatile d8-d15 around MpGEMM's streaming code."""

import re
from pathlib import Path

SAVE = ["stp d8,d9,[sp,#-64]!", "stp d10,d11,[sp,#16]",
        "stp d12,d13,[sp,#32]", "stp d14,d15,[sp,#48]", "smstart"]
RESTORE = ["smstop", "ldp d14,d15,[sp,#48]", "ldp d12,d13,[sp,#32]",
           "ldp d10,d11,[sp,#16]", "ldp d8,d9,[sp],#64"]

for name in ("row_packa", "row_kernel_16x64", "row_kernel_64x16"):
    src = Path(f"mp/src/{name}.S").read_text()
    for op, lines in [("smstart", SAVE), ("smstop", RESTORE)]:
        src, count = re.subn(r"^\s*" + op + r"\s*$", "\n    " + "\n    ".join(lines) + "\n",
                             src, flags=re.MULTILINE)
        if count != 1:
            raise SystemExit(f"Unexpected {op} count in {name}")
    Path(f"abi_{name}.S").write_text(src)
