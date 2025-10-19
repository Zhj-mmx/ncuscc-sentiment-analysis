# model_evaluation.py
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

class ReviewDataset:
    """简化版数据集类"""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def evaluate_model():
    """评估训练好的模型"""
    print("开始模型评估...")
    
    # 使用CPU
    device = torch.device('cpu')
    
    # 加载训练好的模型
    try:
        model = BertForSequenceClassification.from_pretrained('./trained_model')
        tokenizer = BertTokenizer.from_pretrained('./trained_model')
        model.to(device)
        print("✅ 成功加载训练好的模型")
    except:
        print("❌ 无法加载训练好的模型，使用原始模型")
        model = BertForSequenceClassification.from_pretrained('./bert_base_chinese', num_labels=3)
        tokenizer = BertTokenizer.from_pretrained('./bert_base_chinese')
        model.to(device)
    
    # 加载验证数据
    val_df = pd.read_csv('val_data.csv')
    print(f"验证数据: {len(val_df)} 条")
    
    # 创建数据集
    val_dataset = ReviewDataset(
        val_df['text_clean'].values,
        val_df['label'].values, 
        tokenizer
    )
    
    # 创建数据加载器
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    # 评估
    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            predictions = torch.argmax(outputs.logits, dim=-1)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_predictions)
    
    print(f"\n📊 模型评估结果:")
    print(f"准确率: {accuracy:.4f}")
    
    print(f"\n📋 分类报告:")
    print(classification_report(all_labels, all_predictions, 
                              target_names=['好评', '中评', '差评']))
    
    print(f"\n🎯 详细预测结果:")
    label_names = {0: "好评", 1: "中评", 2: "差评"}
    for i, (text, true_label, pred_label, probs) in enumerate(zip(val_df['text_clean'], all_labels, all_predictions, all_probabilities)):
        status = "✅" if true_label == pred_label else "❌"
        print(f"\n{status} 样本 {i+1}:")
        print(f"   文本: {text}")
        print(f"   真实: {label_names[true_label]}")
        print(f"   预测: {label_names[pred_label]}")
        print(f"   概率: 好评{probs[0]:.3f}, 中评{probs[1]:.3f}, 差评{probs[2]:.3f}")
    
    return accuracy, all_predictions, all_labels

if __name__ == "__main__":
    evaluate_model()
