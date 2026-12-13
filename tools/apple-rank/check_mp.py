"""Verify the Apple calling convention at both MpGEMM boundaries."""
import re
import subprocess


def functions(path):
    asm = subprocess.check_output(["otool", "-tvV", path], text=True)
    return dict(re.findall(r"^_([\w]+):\n(.*?)(?=^_[\w]+:|\Z)", asm, re.M | re.S))


adapter = functions("peers.dylib")
dispatch = functions("apple_dispatch.o")
for wrapper, name in (("mp", "row_sgemm"), ("mpcol", "col_sgemm")):
    if re.search(r"\b[dqsvz](8|9|1[0-5])\b", dispatch[name]):
        raise SystemExit(f"{name} uses nonvolatile SIMD registers")
    code = adapter[wrapper]
    call = re.search(r"\bbl\s+_" + name + r"\b", code)
    if not call:
        raise SystemExit(f"call to {name} missing")
    for register in range(8, 16):
        for op, part in (("stp", code[:call.start()]), ("ldp", code[call.end():])):
            if not re.search(rf"\b{op}\b.*\bd{register}\b.*\[sp", part):
                raise SystemExit(f"{wrapper} missing {op} of d{register}")
    print(f"{wrapper} preserves d8-d15 once around {name}")
