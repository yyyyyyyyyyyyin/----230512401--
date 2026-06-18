真实数据集接入说明

项目现在只使用真实数据，不再生成或回退到模拟数据。

数据加载优先级：

1. 本地真实数据文件
   支持的默认文件名：
   - data/real_reviews.csv
   - data/chnsenticorp.csv
   - data/ChnSentiCorp.csv
   - data/ChnSentiCorp_htl_all.csv

2. Hugging Face 上的 ChnSentiCorp

本地真实数据文件格式要求：

- 必须包含文本列和标签列
- 文本列可用列名：
  text / sentence / review / reviews / content / comment
- 标签列可用列名：
  label / labels / sentiment / polarity
- 标签值必须是 0 或 1
  - 0 表示消极
  - 1 表示积极

推荐做法：

- 直接将真实数据保存成 data/real_reviews.csv
- 列名统一为：
  text,label

示例：

text,label
这家酒店服务很好，房间干净整洁，下次还会再来,1
体验很差，前台态度不好，而且房间有异味,0

说明：

- 如果本地真实数据不存在，程序会尝试联网加载 Hugging Face 数据集。
- 如果远程数据也不可用，程序会直接报错，不再回退到模拟数据。
