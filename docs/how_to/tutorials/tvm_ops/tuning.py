
import os
from datetime import datetime
import tempfile
from typing import Optional, Union, List

import tvm
from tvm import relax
from tvm import meta_schedule as ms
from tvm.meta_schedule.runner.config import EvaluatorConfig

def apply_tuning_post(mod: tvm.ir.IRModule,
                      target,
                      trials: int = 800,
                      work_dir: Optional[str] = None):
    if os.getenv("CI", "") == "true":
        return mod
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="tune_post_")
    else:
        work_dir += datetime.now().strftime("/%m%d_%H%M/")

    # 1. Keep PrimFunc, and drop extern
    tune_mod = tvm.IRModule()
    for gvar, func in mod.functions.items():
        if isinstance(func, tvm.tir.PrimFunc) and "call_dltensor" not in str(func.body):
            tune_mod[gvar] = func
    if not tune_mod.functions:
        print("[apply_tuning_post] no TIR can be tune")
        return mod

    # 2. tune ¡ú apply£¬ **without running any pipeline**
    # database = ms.database.JSONDatabase(path_workload=os.path.join(work_dir, "workload.json"),
    #                                     path_tuning_record=os.path.join(work_dir, "tuning_record.json"))
    
    max_workers = 6
    builder = ms.builder.LocalBuilder(max_workers=max_workers)
    print("max_workers:", builder.max_workers)
    
    database = ms.tune_tir(
        mod=tune_mod,
        target=target,
        max_trials_global=trials,
        num_trials_per_iter=64,
        work_dir=work_dir,
        builder=builder,
        runner=ms.runner.LocalRunner(
            evaluator_config=EvaluatorConfig(
                number=3,
                repeat=1,
                min_repeat_ms=100,
            )
        )#,
        # cost_model=ms.cost_model.XGBModel(
        #     extractor=ms.feature_extractor.PerStoreFeature(),
        #     adaptive_training=False,
        # ),
        # strategy=ms.search_strategy.EvolutionarySearch(),
        # post_optimization=True,  # testing post optmization
    )
    
    sch = ms.tir_integration.compile_tir(database, tune_mod, target)
    return mod

    # # 3. inplace replace
    # for gvar, func in tuned_sub.functions.items():
    #     mod[gvar] = func
    # return mod

    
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
