# 20 条样本冒烟测试：验证 moe_dsuta 能跑、参数仍在 GPU、显存与速度
import time, torch, yaml
from src.utils.tool import seed_everything
from src.strategies.load import get_strategy_cls
from src.tasks.load import get_task

cfg_sys = yaml.load(open("config/system/moe-suta.yaml"), Loader=yaml.FullLoader)
cfg_sys["lb_coef"] = 0.01
cfg = {"strategy_name": "moe_dsuta",
       "system_config": cfg_sys,
       "strategy_config": {"update_freq": 5, "memory": 5, "steps": 5, "max_length": 320000}}

seed_everything(666)
strat = get_strategy_cls("moe_dsuta")(cfg)
task = get_task("md_easy")
items = [task[i] for i in range(20)]

class DS:
    task_boundaries = []
    def __len__(self): return len(items)
    def __iter__(self): return iter(items)

t0 = time.time()
res = strat.run(DS())
dt = time.time() - t0
errs, nw = res["wers"], res["n_words"]
print("\n[SMOKE] 20 条 WER=%.2f%%  time=%.1fs  (%.2f s/样本)" %
      (100 * sum(w * n for w, n in zip(errs, nw)) / sum(nw), dt, dt / 20))
print("[SMOKE] adapt_count =", strat.get_adapt_count())
print("[SMOKE] 参数设备 =", next(strat.system.model.parameters()).device)
print("[SMOKE] GPU 峰值显存 = %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
