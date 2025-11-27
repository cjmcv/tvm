
import tvm
from tvm import relax
from tvm import dlight
from tvm.relax import register_pipeline
from tvm.relax.frontend import nn
from tvm import tir

from dispatch import CublasDispatch

from typing import List

def apply_dlight_rules(mod, target):
    with target:
        new_mod = tvm.ir.transform.Sequential(
            [
                relax.get_pipeline("zero"),
                dlight.ApplyDefaultSchedule(  # pylint: disable=not-callable
                    dlight.gpu.Matmul(),
                    dlight.gpu.GEMV(),
                    dlight.gpu.Reduction(),
                    dlight.gpu.GeneralReduction(),
                    dlight.gpu.Fallback(),
                ),
            ]
        )(mod)
        return new_mod


@register_pipeline("opt_mlp")
def _pipeline(  # pylint: disable=too-many-arguments
    ext_mods: List[nn.ExternModule] = None,
):
    ext_mods = ext_mods or []

    @tvm.transform.module_pass(opt_level=0)
    def _pipeline(mod: tvm.ir.IRModule, _ctx: tvm.transform.PassContext) -> tvm.ir.IRModule:
        seq = tvm.transform.Sequential(
            [
                # Phase 1. Passes on high-level operator graph
                # We can enable cublas for further opt imization
                relax.transform.FuseTransposeMatmul(),
                CublasDispatch(),
                
                # Phase 2. Lowering to TIR, inherited TVM Relax's official "zero" pipeline
                relax.transform.LegalizeOps(),
                relax.transform.AnnotateTIROpPattern(),
                relax.transform.FoldConstant(),
                relax.transform.FuseOps(),
                relax.transform.FuseTIR(),
                
                # Phase 3. Passes on TIR
                relax.transform.DeadCodeElimination(),
                # === NEW 2 ===
                # tir.transform.InjectSharedMemorySwizzle(),
                tir.transform.InjectSoftwarePipeline(),
                tir.transform.LoopPartition(),
                tir.transform.VectorizeLoop(),
                
                # Phase 4. Low-level Optimizations
                dlight.ApplyDefaultSchedule(
                    dlight.gpu.Matmul(),
                    dlight.gpu.GEMV(),
                    dlight.gpu.Reduction(),
                    dlight.gpu.GeneralReduction(),
                    dlight.gpu.Fallback(),
                ),
                
                # === NEW 3 ===
                tir.transform.TransformMmaBufferLayout(),
                # tir.transform.LowerCrossThreadReduction(),
                
                # Phase 5. Lowering to VM bytecode
                # === NEW 4 ===
                relax.transform.DataflowUseInplaceCalls(),

                relax.transform.RewriteDataflowReshape(),
                relax.transform.ToNonDataflow(),
                relax.transform.RemovePurityChecking(),
                relax.transform.CallTIRRewrite(),
                relax.transform.StaticPlanBlockMemory(),
                relax.transform.RewriteCUDAGraph(),
                relax.transform.LowerAllocTensor(),
                relax.transform.KillAfterLastUse(),
                relax.transform.LowerRuntimeBuiltin(),
                relax.transform.VMShapeLower(),
                relax.transform.AttachGlobalSymbol(),
                relax.transform.AttachExternModules(ext_mods),
                
            ]
        )
        mod = seq(mod)
        return mod

    return _pipeline
