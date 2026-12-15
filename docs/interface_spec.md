# 公共接口草案

## 已确定的协作约定

公共数据交换统一使用 PyTorch Tensor。接口修改先更新本文并协调受影响成员。以下形状和调用均为候选方案，尚未完成官方一致性验证或实现。

## 建议方案

任务 | coords | prediction | target
---|---|---|---
一维 | [N, 1] | [N, 1] | [N, 1]
二维 RGB | [H*W, 2] | [H*W, 3] | [H*W, 3]

N 表示采样点数，H、W 表示高、宽。建议 float32。建议调用如下，评价返回字典。

```python
prediction = model(coords)
loss = criterion(prediction, target)
metrics = evaluate(prediction, target)
```

## TODO 待确认

- 蔡雨含、曾洢娜、王添悦核对官方坐标归一化区间、x/y 顺序、meshgrid 的 indexing 方式、RGB 预处理和展平顺序。用非方形样例验证四角像素与恢复结果。
- 郭旭娇确认 FFT Loss 实际输入形状、空间尺寸传递方式及 FFT 变换维度。不能直接从展平长度推断高宽。
- 何宣仪确认分频段误差的数学定义、最终评价指标字段及单位。

确认时附上对应版本、源码位置和最小测试结果，再将条目移入已确定部分。
