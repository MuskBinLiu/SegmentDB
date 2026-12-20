# SegmentDB 传统机器学习与两个外部测试子集

[English](tml-test-subsets.md) · [论文与表 10 发表值](https://doi.org/10.34133/hds.0511) · [代码许可证](../LICENSE)

本仓库提供 [PPG-BP](#从公开原库生成-ppg-bp-两个版本) 和 [Ring-BP-Dynamic](#ring-bp-dynamic-本地重建) 的原始划分、选取规则和处理代码。两库输入均需另行取得。源码中不含逐条观测、归档预测或模型权重。生成特征表无需 Spark、Hadoop、GPU 或模型训练。

## 从公开原库生成 PPG-BP 两个版本

1. 打开 [Figshare 的 PPG-BP 第 5 版](https://doi.org/10.6084/m9.figshare.5459299.v5)，单独下载 [PPG-BP Database.zip](https://ndownloader.figshare.com/files/9441097)。保留原始 ZIP。整页文件合并下载或重新压缩会导致校验失败。
2. 在项目根目录用 Python 3.11 执行以下命令，把路径改成本机 ZIP 所在位置。安装依赖后可断网运行。

```bash
python -m pip install -e ".[ppgbp]"
python -m examples.replay_ppgbp "/path/to/PPG-BP Database.zip"
```

默认生成原始测试分区。若需论文使用的完整外部评估集，可另外执行以下命令。重复运行同一范围时，用 `--root 新目录` 避免覆盖已有结果。

```bash
python -m examples.replay_ppgbp "/path/to/PPG-BP Database.zip" --scope paper
```

| 输出目录 | 记录组 | 历史复现版 | 去重版 | 30 项输入全缺失的窗口 |
| --- | ---: | --- | --- | ---: |
| `cohorts/ppg-bp-test/` | 73 | `historical-test.parquet`，154 行 | `deduplicated-test.parquet`，77 行 | 46 |
| `cohorts/ppg-bp-paper/` | 219 | `historical-external.parquet`，452 行 | `deduplicated-external.parquet`，226 行 | 133 |

[生成脚本](../examples/replay_ppgbp.py)验证源文件和划分的 SHA-256，按历史四位小数精度对窗口键、分区、批次、血压、缺失值及全部特征做整表校验，检查去重版与较新批次逐列相等。两个文件写入后会再读回核对，目录中的 `replay.json` 记录校验值和数量。验证环境为 Python 3.11、NumPy 1.26.4、SciPy 1.14.1、pandas 2.2.3、PyArrow 17.0.0 和 openpyxl 3.1.5。

### 如何还原原始划分和两批特征

- [划分文件](../splits/ppg-bp-v5.json)按原始表中数值型 `subject_ID` 升序排列，从 1 开始计数。`test_positions` 保存原始 73 个测试组的位置，剩下 146 个属于原始训练分区。历史脚本没有固定随机种子。论文训练只使用 VitalDB，PPG-BP 的两个分区均用于外部评估。
- `last_clip` 依次保存每组最后保留的片段序号，范围为 1 至 3。[信号处理代码](../segmentdb/ppgbp.py)将 2,100 个采样点重采样到 210 点，平滑后检测波谷，用三次样条去除基线。早期片段的样条节点不足时，旧程序保留一行空特征并继续尝试后续片段。测试分区因此多出 4 个窗口，完整外部库多出 7 个窗口。
- 旧程序遇到两个候选脉搏时会随机选取。`second_choice_positions` 标记需要选第二个候选的位置。完整外部库中有 37 个双候选末片段未通过筛选，旧档未保存当时的随机选择。取第一个候选可以复现全部拒绝结果，无法据此恢复原始随机序列。
- 两批共用选中的代表脉搏。早期批次按完整精度统计振幅分布，较新批次先将振幅保留两位小数，再计算 Hx 与 SEN。两版均保留选搏失败的窗口。已按组和窗口核对历史档案中的批次、划分、血压和全部 30 个特征。

### 评估本地生成的文件

本地生成的分组编号来自公开记录的排序位置，窗口编号为原始片段序号减一。持有原库的人可以据此关联原表。请将 ZIP、生成的特征和预测文件保留在本地。这里的编号与单独归档包的随机编号不同，不能直接套用归档预测。生成特征表本身不会产生论文预测值或表 10 的分数。

如果另有获准使用并带原始分区的 VitalDB 特征表，可以只对本地生成的 PPG-BP 去重版运行以下示例。

```bash
python -m pip install -e ".[models,ppgbp]"
python -m examples.train_vitaldb cohorts/vitaldb.parquet runs/ppg-local --tml --split original --model linear_regression --external cohorts/ppg-bp-test/deduplicated-test.parquet
python -m examples.evaluate_tml cohorts/ppg-bp-test/deduplicated-test.parquet runs/ppg-local/ppg-bp.parquet --scope subset
```

复核历史双批次时，将两条命令中的特征文件都换成 `historical-test.parquet`，使用新输出目录。按论文完整范围评估时，改用 `cohorts/ppg-bp-paper/historical-external.parquet`，评估参数改成 `--scope paper`。单批次均使用 `--scope subset`。

## Ring-BP-Dynamic 本地重建

请使用获准访问的同版对齐数据。目前尚未核实该版本的公开下载入口。持有同版数据的人可以通过[划分文件](../splits/ring-bp-dynamic-v1.json)关联记录组、保留窗口和选搏结果。请将输入数据和生成的表格保留在本地。

### 输入和运行命令

示例使用 `Ring-BP-Dynamic` 作为输入根目录，根目录名可自定。请保留 63 个有记录的子目录原名，脚本按这些名称排序确定分组位置。每个子目录应恰有一个 CSV 同时包含已同步的 `ppg_infrared`、`sbp`、`dbp` 三列，采样率为 100 Hz，血压单位为 mmHg。可以只保留这三列，也可保留其他附表。另一个空目录可省略。请保留采样行顺序和缺失位置。脚本从完成血压降采样和同步后的文件开始处理。

在仓库根目录安装依赖，再按需要运行测试分区或完整队列命令。请将示例路径替换为实际输入目录。同一范围再次运行时，用 `--root` 指定新的输出父目录。

```bash
python -m pip install -e ".[ring]"
python -m examples.replay_ring "/path/to/Ring-BP-Dynamic"
python -m examples.replay_ring "/path/to/Ring-BP-Dynamic" --scope paper
```

| 输出目录 | 记录组 | 历史复现版 | 去重版 |
| --- | ---: | --- | --- |
| `cohorts/ring-bp-dynamic-test/` | 10 | `historical-test.parquet`，348 行 | `deduplicated-test.parquet`，174 行 |
| `cohorts/ring-bp-dynamic-paper/` | 28 | `historical-external.parquet`，792 行 | `deduplicated-external.parquet`，396 行 |

### 如何从记录组重建两个批次

1. **分组。** 按 Python 默认字符串顺序对 63 个有记录的原目录名排序，从 1 编号。输出组号采用 `r001` 形式，数字表示原始排序位置。映射保存筛选后仍有窗口的 28 个组。每组 `original_split` 沿用原始划分，训练分区 18 组、222 窗，测试分区 10 组、174 窗，两者没有组别交叉。论文将这两个分区合并用于外部评估，模型只用 VitalDB 训练。
2. **筛窗。** [信号处理代码](../segmentdb/ring.py)按原始行序每 3,000 个采样点连续分窗。要求三通道均无缺失，SBP 中位数在 70–220 mmHg 之间，DBP 中位数在 40–140 mmHg 之间，均含边界。历史筛选使用 PPG **线性信噪比** ≥ 3.07、自相关峰值 ≥ 0.6。通用 Spark 流程默认按 dB 计算，会改变入选窗口。
3. **选搏。** `windows` 中每行依次为原始窗口序号、早批选搏序号和后批选搏序号，三项均从 0 开始。序号 `i` 选取第 `i` 个波谷到第 `i + 1` 个波谷之间的采样点，含左端、不含右端。早批 `earlier` 按 PPG 原序检测波谷，后批 `later` 将同一窗内的 PPG 采样点倒序后检测波谷。选搏序号通过匹配归档特征恢复，重建时直接使用，无需重新随机抽取。
4. **核验。** [生成脚本](../examples/replay_ring.py)根据归档基准校验历史复现版，并核对去重版与 `later` 批次完全一致。两批共用同一窗口的参考血压。可在输出目录查看 `replay.json`。本地生成的编号可能与私有归档不同，评估时应使用对应版本重新生成预测。脚本仅重建输入表，不产生模型预测或表 10 指标。

原始划分以记录组为单位，使用 `test_size=0.33`，没有固定随机种子。脚本直接沿用已保存的分组。默认模式处理 10 个测试组，完整队列模式核对全部 63 组，包括应当没有窗口入选的 35 组。整表校验覆盖组号、窗口号、分区、批次、两项参考血压和 30 项特征，含缺失位置。验证环境为 Python 3.11、NumPy 1.26.4、SciPy 1.14.1、pandas 2.2.3 和 PyArrow 17.0.0。

## 从 GitHub 重新克隆后的核验结果

从 GitHub 克隆 SegmentDB 的 `c65770d` 提交，在独立的 Python 3.11 环境按 README 安装依赖。用 Figshare 的 PPG-BP v5 原版 ZIP 和经授权取得的同版本 Ring-BP-Dynamic 100 Hz 对齐记录，分别运行了默认测试模式和 `--scope paper`。

| 数据集 | 范围 | 记录组 | 历史复现版行数 | 去重版行数 |
| --- | --- | ---: | ---: | ---: |
| PPG-BP | 原始测试集 | 73 | 154 | 77 |
| PPG-BP | 论文完整外部队列 | 219 | 452 | 226 |
| Ring-BP-Dynamic | 原始测试集 | 10 | 348 | 174 |
| Ring-BP-Dynamic | 论文完整外部队列 | 28 | 792 | 396 |

生成的 8 张表均与此前从 05 导出的原始特征归档一致。按记录组核对了原始分区、窗口数、批次、两项参考血压、30 项特征及缺失位置。每张去重表都与相应历史复现版的后批逐行一致。

归档副本重编了组号和窗口号。PPG-BP 的 `train` 分区有 8 组构成 4 对同值记录，特征均缺失。已确认这 8 组的分区、内容和出现次数一致，表里的数值无法区分每对中的原始组别。[核验所用提交](https://github.com/MuskBinLiu/SegmentDB/commit/c65770d948922d1ef2ae32a0c706b3f3cb909041)

## 从哪里读代码

1. [训练入口](../examples/train_vitaldb.py)读取 VitalDB 和外部库的特征表。`--model` 选择回归器，`--tml` 按库输出带批次标识的预测。
2. [模型实现](../segmentdb/modeling.py)集中定义了 11 种回归器。先看 `fit_predict` 的训练流程，再看 `split_subjects` 如何隔离受试者、`pulse_predictors` 如何构造特征。Linear Regression、Lasso 和 CatBoost 的构造参数在 `_regressor` 中，调参范围在 `_search_stages` 中。
3. [测试包校验](../examples/check_tml_subsets.py)验证文件摘要、原始划分和去重规则。[评估入口](../examples/evaluate_tml.py)按窗口对齐预测和参考血压，先在组内算指标，再对各组等权平均。

没有授权数据时，可直接阅读[合成数据训练示例](../tests/test_modeling.py)中的 `test_tml_cli_preserves_batches_and_missing_predictors`，并按下方的“安装并检查”运行。

## 怎么选版本

| 测试子集 | 记录组 | 历史复现版行数 | 去重版行数 | 30 项输入全缺失的窗口 |
| --- | ---: | ---: | ---: | ---: |
| PPG-BP | 73 | 154 | 77 | 46 |
| Ring-BP-Dynamic | 10 | 348 | 174 | 0 |

- **历史复现版** `historical-test.parquet` 保存同一窗口的两批特征 `earlier` 和 `later`。两行共用同一组血压标签。需要用归档预测复核历史测试子集指标时选这个版本，无需模型权重或训练数据。
- **去重版** `deduplicated-test.parquet` 只保留较新的 `later` 批次，和保留的单批次特征快照一致。每个窗口一行。适合用新模型评估，需提供能对应到该批次的新预测。

两版的记录组、窗口和血压标签一致。去重版是历史版的子集，**同一次评估只能选一个版本**。PPG-BP 有 31 个窗口两批的代表脉搏相同，差异在 Hx、SEN 两个特征。其余 46 个窗口的两批输入均缺失，为保留原始划分仍然收录。Ring 的同一窗口在两批选出了不同的代表脉搏。

论文表 8 和表 10 使用完整外部评估集，包含两个外部库各自的 train 和 test 分区。PPG-BP 共 452 行，Ring 共 792 行。训练模型只使用 VitalDB 的训练分区。用下方命令计算的测试子集指标**不能直接当作论文表 10 的结果**。引用时以论文发表值为准。测试子集使用 `--scope subset`，不使用 `--scope paper` 或 `--reference`。

## 安装并检查

在有 `pyproject.toml` 的项目根目录运行。建议使用独立的 Python 3.11 环境。只有源码也能运行以下合成数据测试。

```bash
python -m pip install -e ".[models,ppgbp]"
python -m unittest discover -s tests -p "test_replay_ppgbp.py"
python -m unittest discover -s tests -p "test_modeling.py"
python -m unittest discover -s tests -p "test_evaluate_tml.py"
python -m unittest discover -s tests -p "test_check_tml_subsets.py"
```

## 单独校验含归档预测的完整测试包

本地重建的两个库均已自动校验，可跳过本节。以下步骤仅适用于另行获得授权、带有配套预测和汇总文件的完整测试包。请将其解压到另一份项目的 `cohorts/` 或使用不同的根目录，保留以下结构。

```text
cohorts/
  ppg-bp-test/
  ring-bp-dynamic-test/
```

每个目录都含两版特征表、归档预测 `archive-predictions.parquet`、测试子集汇总 `test-scores.csv`、README、清单及 SHA-256 校验值。以下命令离线检查文件校验值、原始测试划分、批次、标签和预测覆盖情况，不会训练或重算指标。

```bash
python -m examples.check_tml_subsets --root cohorts
```

仅有一个库时，加 `--dataset ppg-bp` 或 `--dataset ring-bp-dynamic`。两个库分别应显示 77 和 174 个唯一窗口。

## 运行历史复现版

有源码和一个测试包即可运行该库对应的命令。每条命令输出一个新 CSV。再次运行时请换用新的输出文件名。

```bash
python -m examples.evaluate_tml cohorts/ppg-bp-test/historical-test.parquet cohorts/ppg-bp-test/archive-predictions.parquet --scope subset --output ppg-historical.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/historical-test.parquet cohorts/ring-bp-dynamic-test/archive-predictions.parquet --scope subset --output ring-historical.csv
```

输出可与对应目录的 `test-scores.csv` 比对。先在记录组内分别计算指标，再对各组等权平均。ME、MAE、SDE 和 RMSE 的单位为 mmHg。SDE 沿用历史程序的总体标准差。R 为皮尔逊相关系数，组内参考血压恒定时无定义。`n_subjects` 表示实际参与该项平均的记录组数。

每个模型对同一窗口的每个目标有两个归档预测。`prediction_slot` 的 0 和 1 仅保留原始行次序。旧预测没有保存批次标识，**不能取第 2 行充当较新批次的预测**。程序会拒绝用这份归档预测给去重版打分。

## 运行去重版

先按以下任一方式准备带有 `batch` 的新预测，再执行评估命令。

### 方式一　用单独的 VitalDB 数据训练

自行提供获准使用的 `cohorts/vitaldb.parquet`，需包含 `dataset`（值为 `vitaldb`）、`subject_id`、`window_id`、`original_split`（`train` 或 `test`）、`sbp`、`dbp` 及[30 个原始特征列](../segmentdb/modeling.py)。程序检查分组无交叉，只在 VitalDB 训练分区拟合模型及预处理。请使用新的输出目录。如果只评估一个库，删去另一个库对应的 `--external` 参数。

```bash
python -m examples.train_vitaldb cohorts/vitaldb.parquet runs/linear --tml --split original --model linear_regression --external cohorts/ppg-bp-test/deduplicated-test.parquet --external cohorts/ring-bp-dynamic-test/deduplicated-test.parquet
```

该示例为 SBP 和 DBP 分别拟合普通线性回归，只保存预测文件。模型选项包括 `linear_regression`、`lasso_regression`、`bayesian_regression`、`decision_tree`、`random_forest`、`gbdt`、`adaboost`、`knn`、`xgboost`、`lightgbm` 和 `catboost`。使用后三种模型前安装 `python -m pip install -e ".[models,boosters]"`。指定 `--model all` 可运行全部模型，`--tune` 可启用相应模型的参数搜索。

### 方式二　提供自己模型的预测

每个库准备一份 Parquet。保留去重版的 `dataset`、`subject_id`、`window_id` 和 `batch`（值为 `later`），另加 `model`、`target` 和 `prediction`。模型名取自上面的列表。对每个窗口，每个模型分别提供一行 `SBP` 和一行 `DBP`。预测值须为有限数值，单位为 mmHg。将下方命令中的预测文件改成实际路径。

### 评估新预测

```bash
python -m examples.evaluate_tml cohorts/ppg-bp-test/deduplicated-test.parquet runs/linear/ppg-bp.parquet --scope subset --output ppg-deduplicated.csv
python -m examples.evaluate_tml cohorts/ring-bp-dynamic-test/deduplicated-test.parquet runs/linear/ring-bp-dynamic.parquet --scope subset --output ring-deduplicated.csv
```

## 字段、论文口径和数据使用

- 窗口键为 `dataset`、`subject_id` 和 `window_id`。同一次构建的两版共用编号，`subject_seg_id` 与记录组编号一致。测试子集的 `original_split` 全部为 `test`，完整外部队列保留 `train` 和 `test` 两个分区。SBP、DBP 单位为 mmHg。程序从 30 个输入列派生第 31 个预测量 `ST = PW - DT`。非有限数值和 −99999 视为缺失。
- 归档中标为 Linear Regression 和 Lasso 的预测相同。当前代码分别实现两种模型。核对完整外部评估集时，PPG-BP 的 Lasso 和两库的 CatBoost 舒张压部分指标与论文存在差异。历史复现版忠实保留归档输出，发表值单独保存。
- MIT 许可证仅覆盖代码。数据和预测需按各自来源单独核对授权。重新编号后仍有数据关联风险。请引用 [SegmentDB](https://doi.org/10.34133/hds.0511)。使用 PPG-BP 时另请引用[原始研究](https://doi.org/10.1038/sdata.2018.20)与[数据来源](https://doi.org/10.6084/m9.figshare.5459299)。
