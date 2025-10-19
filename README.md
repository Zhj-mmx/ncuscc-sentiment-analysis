# 商品评价情感分类

基于BERT的中文情感分类模型，准确率87.5%。

## 运行方法
```bash
pip install transformers torch pandas scikit-learn
python download_model.py
python data_preprocessing.py
python model_training_cpu.py
python model_evaluation.py
文件说明
download_model.py: 下载BERT模型

data_preprocessing.py: 数据预处理

model_training_cpu.py: 模型训练

model_evaluation.py: 模型评估

sample_ecommerce_reviews.csv: 示例数据
