
import os
import tempfile
import numpy as np
import tvm
from tvm import IRModule, relax

# Import cublas pattern
import tvm.relax.backend.cuda.cublas as _cublas

# Define a new pass for CUBLAS dispatch
@tvm.transform.module_pass(opt_level=0, name="CublasDispatch")
class CublasDispatch:
    def transform_module(self, mod: IRModule, _ctx: tvm.transform.PassContext) -> IRModule:
        # Check if CUBLAS is enabled
        if not tvm.get_global_func("relax.ext.cublas", True):
            raise Exception("CUBLAS is not enabled.")

        # Get interested patterns
        patterns = [relax.backend.get_pattern("cublas.matmul"), 
                    relax.backend.get_pattern("cublas.matmul_bias")]
        # Note in real-world cases, we usually get all patterns
        # patterns = relax.backend.get_patterns_with_prefix("cublas")

        # Fuse ops by patterns and then run codegen
        mod = relax.transform.FuseOpsByPattern(patterns, annotate_codegen=True)(mod)
        mod = relax.transform.RunCodegen()(mod)
        return mod

def get_cublas_info():
    for p in relax.backend.get_patterns_with_prefix("cublas"):
        print(p.name, "->", str(p.pattern))