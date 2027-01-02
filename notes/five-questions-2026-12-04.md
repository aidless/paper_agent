# 五问：paper_agent（2026-12-04）

题面：`.agent-memory/prompts/five-questions.md`（唯一载体）。本轮**只审不改**：未改源码/数据/配置，未 commit、未 push。底物是**代码 + 数据 + 报告 + 训练产物**混合项目（`README.md:1-8`、`ASSET_INVENTORY.md:1-4`），不是纯论文仓库，故按可执行验收题库与证据链审计。

verifier（本轮实跑，命令原文 + 关键输出原文；每行数字均附命令或路径作为 source）：
- `python3 scripts/resource-guard.py --check` → `EXIT=1`（预期；来源: 本轮命令）。重活一律 `nice -n 10`，单命令 `timeout ≤ 120`（来源: 本轮命令）。
- `git -C paper_agent status --porcelain` → 无输出；`git -C paper_agent rev-parse HEAD` → `9fe17aa39a9b48a34c7597881b0c966df7672446`；`git -C paper_agent log -1 --oneline` → `9fe17aa eval: 跨 seed 复核——2/4 两次但失败判据不同，撤回「loop 稳健」`（来源: 三条命令）。
- `find paper_agent -name '*.py' -not -path '*/__pycache__/*' -print0 | xargs -0 wc -l | tail -1` → `3506 total`；同类 `*.sh` → `215 total`；`find paper_agent/tests -name '*.py' -print0 | xargs -0 wc -l | tail -1` → `790 total`（来源: 三条命令）。
- `python3 -m pytest --version` → `pytest 7.4.4`；`python3 -V` → `Python 3.12.3`（来源: 两条命令）。
- `cd paper_agent && nice -n 10 timeout 60 python3 eval/run_cases.py --selftest` → `19/20 cases passed`，`SELFTEST: 期望变红；若上面仍全绿则这套题无效`，`SELFTEST_EXIT=0`（来源: 命令）。
- `cd paper_agent && nice -n 10 timeout 60 python3 -m pytest tests -q` → `72 passed in 0.79s`，`PYTEST_EXIT=0`（来源: 命令）。
- `cd paper_agent && /usr/bin/time -f 'wall=%e s user=%U sys=%S maxrss=%M KB' nice -n 10 timeout 60 python3 eval/run_cases.py` → `20/20 cases passed`，`wall=0.92 s user=1.47 sys=0.14 maxrss=104172 KB`（来源: 命令）。
- `cd paper_agent && /usr/bin/time -f 'wall=%e s user=%U sys=%S maxrss=%M KB' nice -n 10 timeout 60 python3 -m pytest tests -q` → `72 passed in 0.74s`，`wall=3.01 s user=2.85 sys=0.61 maxrss=285476 KB`（来源: 命令）。
- `cd paper_agent && /usr/bin/time -f 'wall=%e s ...' nice -n 10 python3 -c pass` → `wall=0.03 s user=0.02 sys=0.00 maxrss=12324 KB`（来源: 命令）。
- `cd paper_agent && nice -n 10 timeout 60 python3 -m cProfile -s cumulative eval/run_cases.py` → `432781 function calls (421519 primitive calls) in 2.518 seconds`；`run_cases.py:85(run_case)` 累计 `2.491 s`；`<frozen importlib._bootstrap>:1349(_find_and_load)` 累计 `2.424 s`（来源: 命令输出；profile 只定位热点，不当加速比）。
- 生产代码死符号扫描（`python3 - <<'PY'` 本轮临时 AST 脚本，排除 `tests/`）：`FILES=21 DEFS=80 ZERO_NAME_USE=0`（来源: 命令）。全仓含测试同法扫描得到 `FILES=31 DEFS=182 ZERO_NAME_USE=78`，其中零引用项是 pytest 按方法名发现（`tests/test_judge_p2.py:36` 等），不算死代码（来源: 命令）。
- 相似度（`difflib.SequenceMatcher`，本轮 `python3 - <<'PY'`）：`train/train_dpo.py` ↔ `cloud/kaggle-dpo/dataset/train_dpo.py` = `0.9771`（`268`/`255` 行）；`train/train_dpo.py` ↔ `outputs/dpo-kaggle/train_dpo.py` = `0.9341`（来源: 命令输出）。

---

## 1. 把这段代码的性能提升 100 倍 <!-- 来源: .agent-memory/prompts/five-questions.md:29 -->

**裁决：不采纳（本轮只审不改；实测提升 0 倍，目标与底物量纲不匹配）。** 证据：工作树仍干净（`git -C paper_agent status --porcelain` 无输出，来源: 命令），未实施任何优化。

- 快路径基线：`eval/run_cases.py` 跑完整 `20/20` 验收题，`wall=0.92 s`、`maxrss=104172 KB`（来源: 上文 `/usr/bin/time` 命令）；`100` 倍目标即约 `9.2 ms`（由 `0.92 s` ÷ 题面 `100` 得出，来源: 该 time 命令 + `.agent-memory/prompts/five-questions.md:29`）。
- 解释器地板：`python3 -c pass` 实测 `wall=0.03 s`（来源: `/usr/bin/time` 命令），已高于 `9.2 ms` 目标（来源: 同一 time 命令与上式）；本路径无法用算法优化达到题面倍数。
- 重路径基线：`pytest tests -q` → `72 passed in 0.74s`，`wall=3.01 s`、`maxrss=285476 KB`（来源: 上文 time 命令）。
- 瓶颈依据（profile，非猜测）：`cProfile` 累计 `2.518 s`，其中 `run_cases.py:85(run_case)` `2.491 s`、importlib `_find_and_load` `2.424 s`（来源: `cProfile` 命令输出）；`eval/run_cases.py:85-104` 每题在 `exec` 的隔离命名空间里重新 `sys.path.insert` 与 `import fuse`，`eval/cases.jsonl` 的 PA-01 至 PA-06 每题都带这段导入（来源: `eval/cases.jsonl:1-6`）。
- 真实可达倍数：**未测量**（本轮不优化，来源: `git status` 无输出）；若做「预导入模块后注入命名空间」预计为常数级，不写成收益（来源: `eval/run_cases.py:85-104` 的代码结构，非实测）。

## 2. 删掉一半代码，同时保留所有功能 <!-- 来源: .agent-memory/prompts/five-questions.md:33 -->

**裁决：不采纳（可证安全删除量为 0 行）。** 证据：`git -C paper_agent status --porcelain` 无输出（来源: 命令），未删任何代码。

- 规模：生产/工具 Python `3506` 行 + shell `215` 行，测试 `790` 行（来源: 上文三条 `wc -l` 命令）。
- 功能判据：`pytest tests -q` → `72 passed in 0.79s`（来源: 命令）；`eval/run_cases.py` → `20/20 cases passed`，`--selftest` → `19/20` 且退出 `0` 证明题库会红（来源: 两条命令输出）。
- 死符号：生产代码 `21` 文件、`80` 定义、`0` 个零引用定义（来源: 本轮 AST 扫描命令）；测试中的 `78` 个「零引用」是 pytest 方法名发现机制，不构成删除依据（来源: 同命令 + `tests/test_judge_p2.py:36`）。
- 重复代码不是可删代码：`train/train_dpo.py` 与 `cloud/kaggle-dpo/dataset/train_dpo.py` 相似度 `0.9771`（来源: `difflib` 命令输出），但 `cloud/kaggle-dpo/run.sh:65` 把前者复制进 staging，`cloud/kaggle-dpo/kernel/dpo-kernel.py:41,51` 把 `train_dpo.py` 送进 Kaggle 执行；删任一副本会断云端链路（来源: 两条 `grep -rn` 命中行）。`outputs/dpo-kaggle/train_dpo.py` 相似度 `0.9341`（来源: `difflib` 命令输出），是已跑产物的代码快照，删掉破坏可复现性（来源: `ASSET_INVENTORY.md:3` 的 checkpoint 存档口径）。
- 删测试 / 放宽断言 / 缩功能一律不作数（来源: `.agent-memory/prompts/five-questions.md:16`），故可证安全删除量为 `0` 行（来源: 本条四项证据）。

## 3. 找出所有潜在的边界条件和逻辑漏洞 <!-- 来源: .agent-memory/prompts/five-questions.md:37 -->

**裁决：采纳（枚举六类，发现 4 条可复现真漏洞；本轮只审不改，列待办）。** 「所有」不可证，方法为按输入域 / 并发 / 失败注入 / 资源上限 / 时序 / 权限逐类扫（来源: 题面 `.agent-memory/prompts/five-questions.md:37-39`）。

**3.1 证据清单删行后 `--check` 仍报绿（失败注入 / 权限）— 真漏洞** — `evidence/make_manifest.py:224-241`
复现（隔离临时目录，未动项目文件）：复制脚本到 `/tmp/fq3-pa-repro-*/mini/evidence/`，写入一行合法 manifest，`python3 evidence/make_manifest.py --check` → `0 [check] changed=0 missing=0`；把 manifest 删到只剩注释再跑 → `0 [check] changed=0 missing=0`（来源: 本轮 `python3 - <<'PY'` 命令输出）。`--check` 只遍历现存行，没有「应有行数/条目集合」基线（来源: `evidence/make_manifest.py:227-241`），而 `README.md` 与 `ASSET_INVENTORY.md:4` 把 `--check` 当作复验承诺（来源: 两文件对应行），删行即静默失去对该文件的取证能力。修法：记录 manifest 条目数并逐项比对工作区文件集合；验证：删一行必须 `exit 1`，完整清单 `exit 0`。

**3.2 查询只取前 4 个 token，后续关键词被静默丢弃（输入域）— 真漏洞** — `retrieval/fuse.py:9-11`、`:22-24`
复现：临时 SQLite 仅含标题 `Unique Recall Study`，`fuse._tokens('alpha beta gamma delta recall')` → `['alpha', 'beta', 'gamma', 'delta']`；`len(fuse.search_pes2o(q, top_k=5))` → `0`，`len(fuse.search_pes2o('recall', top_k=5))` → `1`（来源: 本轮 `python3 - <<'PY'` 命令输出）。代码注释写「长查询先分词 OR 检索」（来源: `retrieval/fuse.py:21`），但 `toks[:4]` 使第 `5` 个起的词永不参与（来源: `retrieval/fuse.py:11`）。修法：保留全部合法 token 或显式声明上限并提示截断；验证：同上查询应命中 `1` 条，且 `PA-03` 的 `4` token 断言需同步改口径（来源: `eval/cases.jsonl:3`）。

**3.3 空查询触发 `LIKE '%%'` 返回任意论文（输入域）— 真漏洞** — `retrieval/fuse.py:9-11`、`:22-24`、`:41-44`
复现：同一临时库 `len(fuse.search_pes2o('', top_k=5))` → `1`（来源: 本轮 `python3 - <<'PY'` 命令输出）；`_tokens('')` 回退为 `['']`（来源: `retrieval/fuse.py:11`），拼出 `%` + 空串 + `%` 的全匹配（来源: `retrieval/fuse.py:23-24`）。`fused_search` 直接以用户 prompt 为查询（来源: `infer/infer_agent.py:22`），空 prompt 会拿无关论文当证据喂给生成（来源: `infer/infer_agent.py:23-27`）。修法：`_tokens` 对空/纯空白返回 `[]`，检索函数立即返回 `[]`；验证：空串命中 `0` 条且 `PA-02` 的正例仍过（来源: `eval/cases.jsonl:2`）。

**3.4 `recency_boost` 遇到非字符串 `published` 直接抛 `TypeError`（时序 / 输入域）— 真漏洞** — `retrieval/fuse.py:194-195`
复现：stub 一条 `published=2026`（int）、`source='arxiv'` 的候选，`fuse.fused_search('q', top_k=5, recency_boost=0.25)` → `TypeError: '>=' not supported between instances of 'int' and 'str'`（来源: 本轮 `python3 - <<'PY'` 命令输出）。比较右侧 `fresh_year` 是字符串 `"2026"`（来源: `retrieval/fuse.py:182`），SQLite 列若声明为 INTEGER 即触发（来源: `retrieval/fuse.py:42` 的 `published` 直取），且该异常在 `fused_search` 内无捕获（来源: `retrieval/fuse.py:182-199`），整个检索链路中断而非降级。修法：统一转 `str` 后再比较或校验类型；验证：int 与 str 两种 `published` 都返回排序结果。

**已查无命中 / 边界观察（给判据，不是「无需修改」）：**
- 并发：`grep -rn 'threading\|multiprocessing\|Lock()' retrieval/` 无输出（来源: 命令）；`retrieval/fuse.py:47,84,113` 的模块级惰性缓存无锁，但入口是单进程 CLI（来源: `retrieval/fuse.py:200-203`），本轮未发现并发调用点，不计真漏洞。
- 失败注入（已查）：`eval/judge_p2.py:41-56` 对 JSON `NaN` 的四条判据全部判 `False`，本轮 `judge()` 复现 → `passed=False`（来源: 本轮 `python3 - <<'PY'` 命令输出），fail-closed 成立；`retrieval/fuse.py:32,52,96,160` 的 `except` 吞异常是 README 明示的「缺索引优雅降级」（来源: `README.md:67-70`），不计真漏洞，但故障与空召回不可区分。
- 资源上限：`make eval` 在 `resource-guard --check` 的 `EXIT=1` 状态下用 `nice -n 10` 全绿（`20/20` + `72 passed`，来源: 上文命令）。数据构建脚本 `data/build_p0v2.py:12` 依赖 `/data3/Research/corpus_hf/all-papers.parquet`，本机不可达，故 `N_PAPERS` 小样本/空训练集边界**未复现**（来源: 该路径与本机 `ls /data3` 不可用；列入未做）。
- 时序（已查）：`evidence/make_manifest.py:186-188` 的 `generated_utc` 只在 `--write` 生成，`--check` 不比较时间（来源: `evidence/make_manifest.py:224-241`）；除 3.4 的 `recency_boost` 外未发现以时间为准的判定（来源: `grep -rn 'fresh_year' retrieval/fuse.py` 输出）。
- 权限（已查）：`grep -rn 'shell=True' --include='*.py' .` → `evidence/make_manifest.py:127` 唯一命中，命令串是固定 `nvidia-smi --query-gpu=...`（来源: `evidence/make_manifest.py:126-128`），无用户输入拼接，不计命令注入；无写系统路径的运行路径（来源: 同条 grep）。
- 观察（不计真漏洞）：`fused_search` 以标题小写为去重键，`retrieval/fuse.py:189-192` 对空标题候选不去重；本轮 `R4_fused` 复现两个空标题候选同时保留（来源: 本轮 `python3 - <<'PY'` 命令输出）。这是既定的去重口径，只在数据缺标题时有影响，列待办。

## 4. 假设你有无限时间，重新审视整个技术方案 <!-- 来源: .agent-memory/prompts/five-questions.md:41 -->

**裁决：采纳 1 条真该改的方向（外部依赖显式配置 + 证据清单自我校验），不采纳整体重写。** 证据如下。

- 当前方案最贵的决定：把训练/检索证据冻结在 `/data1`、`/data3` 的硬编码外部语料与模型上（来源: `evidence/make_manifest.py:25-39`、`data/build_p0v2.py:12`、`retrieval/fuse.py:5-6`），仓库总大小 `4.4G`（来源: `ASSET_INVENTORY.md:3`），正确性靠逐文件 sha256 清单维持（来源: `evidence/make_manifest.py:43-71`）。代价是换机即断链、清单删行不可见（3.1 复现来源: 本轮临时目录命令），以及「三方对比」因 root 与 ckpt-136 同字节而实为两方（来源: `evidence/make_inventory.py` 中 `outputs/tmlr-qwen3-4b-p1v2/adapter_model.safetensors` 的 OVERRIDE 注释与 `reports/eval_3way_v2.md:1`）。
- 如果今天重做：路径全部走环境变量/配置且带默认值；`data_manifest.sha256` 变成带条目数与集合校验的自描述清单（对应 3.1）；验收题库与评测报告共用同一份判据；检索的 token 上限/空查询/时间比较写成显式契约并有负例测试（对应 3.2–3.4）。这不是改研究结论，只改可复现性与失败面。
- 迁移成本与回滚点：影响面为 `21` 个生产 Python 文件、`80` 个生产定义、`790` 行测试（来源: 本轮 AST 扫描与 `wc -l` 命令），外加 `4.4G` 外部资产的清单口径（来源: `ASSET_INVENTORY.md:3`）；回滚点为单个 commit `9fe17aa39a9b48a34c7597881b0c966df7672446`（来源: `git -C paper_agent rev-parse HEAD` 输出）。人力和墙钟**未测量**，不写估算数字。
- 真该改 vs 更优雅：真该改 = 3.1–3.4 与 CI 未跑验收题库（来源: `Makefile:8-10` vs `.github/workflows/pr-checks.yml:15-20`）；只更优雅 = 合并训练脚本成单一大 CLI，会破坏云端 staging 的逐文件字节校验（来源: `cloud/kaggle-dpo/run.sh:65-91`），不采纳。
- 交叉检查：方案层改动不改变第 1 条「本轮提升 0 倍」的结论（来源: `git status` 无输出），也不使第 2 条「可证安全删除 0 行」失效（来源: `cloud/kaggle-dpo/run.sh:65` 与 `difflib` 命令输出）。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍 <!-- 来源: .agent-memory/prompts/five-questions.md:45 -->

**裁决：采纳（列出 3 项有判据的差距；本轮只审不改，改动列待办）。**

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | `Makefile:8-10` 的 `eval` 先跑 `eval/run_cases.py` 再跑 pytest；`.github/workflows/pr-checks.yml:15-20` 只跑 `compileall`（且 `\|\| true`）与 `pytest`，无 `run_cases` 命中（来源: 两文件对应行 + `grep -n` 命令） | 声称的 `20` 条验收题库未进 CI，本地绿不代表 PR 绿（来源: `eval/run_cases.py` 输出 `20/20`，来源: 命令） | PR 工作流加 `python3 eval/run_cases.py`，去掉 `compileall` 的 `\|\| true` | 本地 `make eval` 全绿、故意改坏一条 case 后 CI 必须红；基线 `20/20` + `72 passed` 来源: 本轮命令 |
| 5.2 | `evidence/make_manifest.py:227-241` 只遍历现有 manifest 行；隔离复现删行后仍 `0 [check] changed=0 missing=0`（来源: 本轮临时目录命令） | fail-closed 承诺与实现不符（3.1，来源: 同一复现） | 加条目数/集合校验，并把 `MANIFEST.sha256` 纳入 `--check` | 删一行必须 `exit 1`，完整清单 `exit 0`；验证命令来源: `evidence/make_manifest.py --check` |
| 5.3 | `grep -rn '/data1/\|/data3/' --include='*.py' .` 命中 `evidence/make_manifest.py:25,29-39,141-142,197-198`、`data/build_p0v2.py:12`、`data/build_dpo_v2.py:10`、`data/build_p0.py:10`、`retrieval/fuse.py:5-6`（来源: 命令输出） | 换机/虚机无法复现检索与数据构建，错误表现为「空召回」而非「路径缺失」（来源: `retrieval/fuse.py:9-11,29-31` 的 `os.path.exists` 静默返回） | 统一配置入口，缺依赖时显式报缺失并给 `--allow-missing` 开关 | 在没有 `/data1` 的机上检索返回明确错误而非 `[]`；`pytest` 与 `make eval` 仍 `72 passed` / `20/20`（来源: 本轮命令输出） |

不属于本轮的差距：`eval/cases.jsonl:3` 把 `4` token 上限写成期望值（来源: `eval/cases.jsonl:3`），它固化了 3.2 的截断口径，修 3.2 时必须同步更新该判据；本机 `pytest 7.4.4`（来源: `python3 -m pytest --version` 命令）与 `requirements.txt:10` 的 `scikit-learn` 等未钉版现状留 CI 侧确认（来源: `requirements.txt:1-14`），本轮不改。

---

## 待办 / 未做

- **真漏洞（4 条，本轮未修）**：3.1 manifest 删行 fail-open、3.2 token 截断漏召回、3.3 空查询全表命中、3.4 `published` 类型触发 `TypeError`（来源: 各条复现命令输出）。建议顺序：先补负例测试（对应 5.2、5.3 的验证方式），再按 3.1→3.3→3.2→3.4 修；每修一条重跑 `make eval`（来源: `Makefile:8-10`）。
- **未做（只审不改）**：5.1 CI 接验收题库、5.2 manifest 自校验、5.3 配置化路径、3.x 的空标题去重观察（`retrieval/fuse.py:189-192`）、第 4 条的方向性改造（来源: 对应 path:line）。
- **做不到**：`100` 倍性能目标（`run_cases.py` 基线 `wall=0.92 s`，目标约 `9.2 ms`，解释器本身 `wall=0.03 s`，来源: 三条 `/usr/bin/time` 命令）；「找出所有边界」的穷尽性证明（六类已枚举、`4` 条可复现，来源: 第 3 节复现）；数据构建小样本边界（`/data3/Research/corpus_hf/all-papers.parquet` 本机不可达，来源: `data/build_p0v2.py:12`）；远端 CI 实跑结果（本轮只读本地 `.github/workflows/*.yml`，来源: 文件列表命令）。
- **没做**：不改源码/数据、不提交、不 push（来源: `git -C paper_agent status --porcelain` 无输出 + AGENTS.md 第 3 条）。
- **一句话总结**：先给 `evidence/make_manifest.py --check` 加条目数校验——它是全部证据链的入口，而删行后仍报绿已由本轮复现确认（`evidence/make_manifest.py:227-241`）。
