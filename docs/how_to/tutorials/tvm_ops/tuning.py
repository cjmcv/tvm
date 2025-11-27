
import os
from datetime import datetime
import tempfile
from typing import Optional, Union, List

import tvm
from tvm import relax

@tvm.transform.module_pass(opt_level=0)
def MetaScheduleTuneApply(mod: tvm.ir.IRModule, _ctx) -> tvm.ir.IRModule:
    if not _ctx.config.get("tune", False):
        return mod

    target      = _ctx.config.get("target", tvm.target.Target.current())
    work_dir    = _ctx.config.get("tune_work_dir", "~/.tvm_tuning_logs/mlp")
    trials      = _ctx.config.get("tune_trials", 800)

    os.makedirs(work_dir, exist_ok=True)

    # 1.  tuning
    # func_filter=lambda name, func: (
    #     "matmul" in name or "decode" in name or "attention" in name
    # ),
    relax.transform.MetaScheduleTuneTIR(work_dir=work_dir, max_trials_global=trials)(mod)

    # 2.  apply
    mod = relax.transform.MetaScheduleApplyDatabase(work_dir=work_dir)(mod)
    return mod

    
def apply_tuning(mod: tvm.IRModule, 
                 target, 
                 trials: int = 2000, 
                 work_dir: Optional[str] = None):
    
    if work_dir is None:
        tmp_dir = tempfile.TemporaryDirectory()
        work_dir = tmp_dir.name
    
    current_time = datetime.now().strftime("/%m%d_%H%M/")
    work_dir = work_dir + current_time 

    if os.getenv("CI", "") != "true":
        with target:
            new_mod = tvm.ir.transform.Sequential(
                [
                    relax.get_pipeline("zero"),
                    relax.transform.MetaScheduleTuneTIR(work_dir=work_dir, max_trials_global=trials),
                    relax.transform.MetaScheduleApplyDatabase(work_dir=work_dir),
                ]
            )(mod)
        return new_mod

def get_tuned_schema(mod: tvm.IRModule, 
                    target, 
                    work_dir: Optional[str] = None):
    with target:
        apply_db = tvm.ir.transform.Sequential([
            relax.get_pipeline("zero"),
            relax.transform.MetaScheduleApplyDatabase(work_dir=work_dir),
        ])
        deploy_mod = apply_db(mod)
        return deploy_mod
