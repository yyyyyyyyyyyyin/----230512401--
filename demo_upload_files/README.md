# 演示上传文件说明

本目录用于演示 Web 端文件上传功能。

支持格式：

- `.txt`
- `.csv`
- `.xls`
- `.xlsx`

推荐字段：

- 文本列优先使用 `text`
- 也兼容 `review` / `comment` / `content` / `sentence`

文件说明：

- `batch_reviews_multiline.txt`
  用于演示“单条评论允许换行，评论之间用空行分隔”。
- `batch_reviews_standard.csv`
  用于演示批量 CSV 上传。
- `object_hotel_reviews.csv`
  用于演示对象评论集合上传。
- `object_hotel_reviews.xlsx`
  用于演示 Excel 上传。

使用建议：

1. 在批量处理页上传 `batch_reviews_multiline.txt`，可直观看到多行评论不会再被拆成多条。
2. 在对象分析页上传 `object_hotel_reviews.csv` 或 `object_hotel_reviews.xlsx`，可直接生成综合评价和词云。
