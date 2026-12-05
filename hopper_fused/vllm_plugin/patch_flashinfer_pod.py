# adds out_p / out_d arguments to flashinfer.BatchPODWithPagedKVCacheWrapper.run in the installed package,
# so POD can write straight into a caller's buffer. run once; it keeps a .orig backup.
import importlib.util, shutil, sys

path = importlib.util.find_spec("flashinfer.pod").origin
src = open(path).read()
start = src.index("class BatchPODWithPagedKVCacheWrapper")
head, body = src[:start], src[start:]
if "out_p: Optional[torch.Tensor] = None" in body:
    print("already patched:", path)
    sys.exit(0)

sig = "        enable_pdl: Optional[bool] = None,\n    ) -> Union["
assert body.count(sig) >= 1, "run signature not found"
body = body.replace(sig, "        enable_pdl: Optional[bool] = None,\n"
                         "        out_p: Optional[torch.Tensor] = None,\n"
                         "        out_d: Optional[torch.Tensor] = None,\n    ) -> Union[", 1)
for t in ["p", "d"]:
    line = f"        out_{t} = torch.empty_like(q_{t})\n"
    assert body.count(line) == 1, f"out_{t} allocation not found"
    body = body.replace(line, f"        if out_{t} is None:\n            out_{t} = torch.empty_like(q_{t})\n")

shutil.copy(path, path + ".orig")
open(path, "w").write(head + body)
print("patched:", path)
