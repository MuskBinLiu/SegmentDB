# SegmentDB 传统机器学习与两个外部测试子集

[English](tml-test-subsets.md) · [论文与表 10 发表值](https://doi.org/10.34133/hds.0511) · [代码许可证](../LICENSE)

**当前仅公开代码和文档。** PPG-BP 和 Ring-BP-Dynamic 的测试子集待授权后再发布。仓库不含测试记录、归档预测、训练数据或模型权重。项目提供 11 种传统机器学习（TML）回归模型的代码，可在 Python 3.11 本地环境运行，无需 Spark、Hadoop 或 GPU。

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
python -m pip install -e ".[models]"
python -m unittest discover -s tests -p "test_modeling.py"
python -m unittest discover -s tests -p "test_evaluate_tml.py"
python -m unittest discover -s tests -p "test_check_tml_subsets.py"
```

后续示例需要另行获得授权的数据。已有测试包的用户可将其解压到项目根目录下的 `cohorts/`，保留以下目录结构。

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

- 窗口键为 `dataset`、`subject_id` 和 `window_id`。记录组和组内窗口均已重新编号。同一次构建的两版共用编号，`subject_seg_id` 与记录组编号一致。`original_split` 全部为 `test`。SBP、DBP 单位为 mmHg。程序从 30 个输入列派生第 31 个预测量 `ST = PW - DT`。非有限数值和 −99999 视为缺失。
- 归档中标为 Linear Regression 和 Lasso 的预测相同。当前代码分别实现两种模型。核对完整外部评估集时，PPG-BP 的 Lasso 和两库的 CatBoost 舒张压部分指标与论文存在差异。历史复现版忠实保留归档输出，发表值单独保存。
- MIT 许可证仅覆盖代码。数据和预测需按各自来源单独核对授权。重新编号后仍有数据关联风险。请引用 [SegmentDB](https://doi.org/10.34133/hds.0511)。使用 PPG-BP 时另请引用[原始研究](https://doi.org/10.1038/sdata.2018.20)与[数据来源](https://doi.org/10.6084/m9.figshare.5459299)。
