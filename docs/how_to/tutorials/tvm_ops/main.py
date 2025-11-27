
import os
import tempfile
import numpy as np
import tvm
from tvm import IRModule, relax
from tvm.relax.frontend import nn
import torch

from mlp import RelaxModel, RelaxModel2
from dispatch import get_cublas_info
from tuning import apply_tuning, apply_tuning_post, get_tuned_schema
import pipeline

######################################################################

get_cublas_info()

input_shape = (1, 2560)
mod, params = RelaxModel(dtype="bfloat16").export_tvm({
    "forward": {"x": nn.spec.Tensor(input_shape, "bfloat16")}
})
mod.show()


device = tvm.cuda(0)
target = tvm.target.Target.from_device(device)
# mod = apply_tuning(mod, target, trials=100, work_dir="./tuning_record")
# # mod = get_tuned_schema(mod, target, work_dir="./tuning_record")
# mod.show()


# mod = pipeline.apply_dlight_rules(mod, target)
# mod.show()

######################################################################
# Deploy the Optimized Model
# --------------------------
# We can build and deploy the optimized model to the TVM runtime.
with target:
    mod = relax.get_pipeline("opt_mlp")(mod)

mod = apply_tuning_post(mod, target, trials=100)#, work_dir="./tuning_record"
mod.show()

ex = tvm.compile(mod, target=target) # , relax_pipeline=relax.get_pipeline("opt_mlp")
# dev = tvm.device("cuda", 0)
vm = relax.VirtualMachine(ex, device)
# Need to allocate data and params on GPU device
data = tvm.runtime.tensor(np.random.rand(*input_shape).astype("bfloat16"), device)
gpu_params = [tvm.runtime.tensor(np.random.rand(*p.shape).astype(p.dtype), device) for _, p in params]
gpu_out = vm["forward"](data, *gpu_params).numpy()
print(gpu_out)


# report = vm.profile("forward", data, *gpu_params)
# print(report)

vm.set_input("forward", data, *gpu_params)
timing_res = vm.time_evaluator("invoke_stateful", device)("forward")
print(timing_res.results)

##########################################################

WARNUP_ROUNDS = 100
TEST_ROUNDS = 200

# stream = torch.cuda.Stream()
for _ in range(WARNUP_ROUNDS):
    vm["forward"](data, *gpu_params)

start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

start_event.record()
for _ in range(TEST_ROUNDS):
    vm["forward"](data, *gpu_params)
end_event.record()
# stream.synchronize()
device.sync() # 

total_elapsed_ms = start_event.elapsed_time(end_event)
avg_elapsed_ms = total_elapsed_ms / TEST_ROUNDS
print(f"avg_elapsed_ms: {avg_elapsed_ms:.6f} ms")