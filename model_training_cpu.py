# model_training_cpu.py
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from sklearn.metrics import accuracy_score
import numpy as np
import time

class ReviewDataset(Dataset):
    """自定义数据集类"""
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
        
        # 使用tokenizer处理文本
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

def train_model():
    """模型训练函数 - 使用CPU版本"""
    print("开始模型训练（使用CPU）...")
    
    # 强制使用CPU
    device = torch.device('cpu')
    print(f"使用设备: {device}")
    
    # 加载tokenizer和模型
    tokenizer = BertTokenizer.from_pretrained('./bert_base_chinese')
    model = BertForSequenceClassification.from_pretrained(
        './bert_base_chinese', 
        num_labels=3
    )
    model.to(device)
    
    # 加载数据
    train_df = pd.read_csv('train_data.csv')
    val_df = pd.read_csv('val_data.csv')
    
    print(f"训练数据: {len(train_df)} 条")
    print(f"验证数据: {len(val_df)} 条")
    
    # 创建数据集
    train_dataset = ReviewDataset(
        train_df['text_clean'].values,
        train_df['label'].values,
        tokenizer
    )
    
    val_dataset = ReviewDataset(
        val_df['text_clean'].values,
        val_df['label'].values, 
        tokenizer
    )
    
    # 创建数据加载器 - 使用更小的batch_size
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
    
    # 设置优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    
    # 训练循环
    num_epochs = 5  # 减少epoch数量
    train_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        epoch_start = time.time()
        
        # 训练阶段
        model.train()
        total_loss = 0
        batch_count = 0
        
        for batch in train_loader:
            batch_count += 1
            # 移动数据到设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if batch_count % 5 == 0:  # 每5个batch打印一次
                print(f"Batch {batch_count}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # 验证阶段
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                predictions = torch.argmax(outputs.logits, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_predictions)
        val_accuracies.append(accuracy)
        
        epoch_time = time.time() - epoch_start
        print(f"平均训练损失: {avg_loss:.4f}")
        print(f"验证准确率: {accuracy:.4f}")
        print(f"本轮耗时: {epoch_time:.1f}秒")
        
        # 显示预测结果
        print("验证集预测结果:")
        label_names = {0: "好评", 1: "中评", 2: "差评"}
        for i, (true_label, pred_label) in enumerate(zip(all_labels, all_predictions)):
            status = "✅" if true_label == pred_label else "❌"
            print(f"  {status} 样本{i+1}: 真实={label_names[true_label]}, 预测={label_names[pred_label]}")
        
        # 早停策略
        if accuracy >= 0.8:
            print("🎉 达到目标准确率，提前停止训练！")
            break
    
    # 保存训练好的模型
    model.save_pretrained('./trained_model')
    tokenizer.save_pretrained('./trained_model')
    print("\n✅ 模型训练完成！")
    print("模型已保存到: ./trained_model")
    
    # 最终评估
    print(f"\n最终验证准确率: {accuracy:.4f}")
    print(f"训练轮数: {epoch+1}")
    
    return model, tokenizer, train_losses, val_accuracies

if __name__ == "__main__":
    train_model()
